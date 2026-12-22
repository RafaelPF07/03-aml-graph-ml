"""PLUMBING: end-to-end experiment runner. Wires plumbing to the core modules.

    config -> load graph -> temporal split (core) -> fit model -> score every node
           -> pick threshold on VAL (core) -> evaluate on TEST (core) -> track + plot
           -> select alerts (core) -> attributions + neighbourhood -> reports (core) -> Markdown

Nothing here decides anything interesting; if a number looks wrong, the bug is most likely in
a core module or in the config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amlgraph import UNKNOWN
from amlgraph.config import ExperimentConfig, dump_config
from amlgraph.data import EllipticGraph, load_graph, subgraph, to_undirected
from amlgraph.explain.attributions import FeatureContribution, top_feature_overlap, top_k_features
from amlgraph.explain.neighbourhood import labels_known_at, neighbourhood_summary
from amlgraph.explain.report import build_alert_report, select_alerts, write_reports
from amlgraph.losses import balanced_sample_weights, pos_weight_from_labels
from amlgraph.metrics import EvaluationResult, evaluate
from amlgraph.models.tabular import build_tabular_model, fit_tabular, predict_scores
from amlgraph.plotting import (
    plot_alert_volume,
    plot_metric_by_step,
    plot_pr_curves,
    plot_training_history,
)
from amlgraph.splits import TemporalSplit, step_mask, temporal_split
from amlgraph.synthetic import make_synthetic_graph
from amlgraph.thresholds import threshold_at_fpr, threshold_max_f1
from amlgraph.tracking import Run, Tracker

log = logging.getLogger(__name__)


@dataclass
class RunOutcome:
    run_dir: Path
    threshold: float
    test: EvaluationResult | None  # None when cfg.eval.use_test is False
    val: EvaluationResult
    scores: np.ndarray


def load_data(cfg: ExperimentConfig) -> EllipticGraph:
    if cfg.data.source == "synthetic":
        return make_synthetic_graph(
            n_steps=cfg.data.synthetic_steps,
            nodes_per_step=cfg.data.synthetic_nodes_per_step,
            seed=cfg.data.synthetic_seed,
            shift_step=cfg.eval.shutdown_step
            if cfg.data.synthetic_steps >= cfg.eval.shutdown_step
            else None,
        )
    return load_graph(cfg.data.raw_dir, feature_set=cfg.data.feature_set)


def make_split(cfg: ExperimentConfig, g: EllipticGraph) -> TemporalSplit:
    return temporal_split(
        g.time_step,
        g.y,
        train_steps=cfg.split.train_steps,
        val_steps=cfg.split.val_steps,
        test_steps=cfg.split.test_steps,
        labelled_only=cfg.split.labelled_only,
    )


def _choose_threshold(cfg: ExperimentConfig, y_val: np.ndarray, s_val: np.ndarray) -> float:
    rule = cfg.eval.threshold_rule
    if rule == "fixed_fpr":
        return threshold_at_fpr(y_val, s_val, cfg.eval.max_fpr)
    if rule == "max_f1":
        return threshold_max_f1(y_val, s_val)
    return 0.5


def _fit_tabular(
    cfg: ExperimentConfig, g: EllipticGraph, fit_mask: np.ndarray
) -> tuple[Any, np.ndarray]:
    model = build_tabular_model(cfg.model.name, cfg.model.params, seed=cfg.seed)
    X_tr, y_tr = g.x[fit_mask], g.y[fit_mask]
    weights = None if cfg.train.loss == "bce" else balanced_sample_weights(y_tr)
    fit_tabular(model, X_tr, y_tr, sample_weight=weights)
    return model, predict_scores(model, g.x)


def _fit_graph(
    cfg: ExperimentConfig, g: EllipticGraph, split: TemporalSplit, run: Run
) -> tuple[Any, np.ndarray, Any]:
    import torch

    from amlgraph.losses import make_loss
    from amlgraph.models.gnn import build_graph_model
    from amlgraph.train import predict_scores as gnn_scores
    from amlgraph.train import set_seed, train_full_batch

    set_seed(cfg.seed)
    ei = to_undirected(g.edge_index) if cfg.data.undirected else g.edge_index
    x = torch.from_numpy(g.x)
    # standardise with TRAIN statistics only
    mu = x[torch.from_numpy(split.train)].mean(0)
    sd = x[torch.from_numpy(split.train)].std(0).clamp_min(1e-6)
    x = (x - mu) / sd
    edge_index = torch.from_numpy(ei)
    # Train on the graph as it stood at the end of validation. Test-period nodes are not even
    # present, so nothing about them can leak; it is also about a third cheaper per epoch.
    past, past_ei = subgraph(ei, g.time_step <= split.val_steps[1])
    pos_weight = pos_weight_from_labels(g.y[split.train])
    loss_fn = make_loss(cfg.train.loss, pos_weight, cfg.train.focal_alpha, cfg.train.focal_gamma)
    model = build_graph_model(cfg.model.name, x.shape[1], cfg.model.params)
    result = train_full_batch(
        model,
        x[torch.from_numpy(past)],
        torch.from_numpy(past_ei),
        torch.from_numpy(g.y[past]),
        torch.from_numpy(split.train[past]),
        torch.from_numpy(split.val[past]),
        loss_fn,
        epochs=cfg.train.epochs,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        patience=cfg.train.patience,
    )
    run.log_table(result.history, "history")
    plot_training_history(result.history, run.path("plots", "history.png"))
    run.log_metrics({"best_epoch": result.best_epoch, "best_val_pr_auc": result.best_val_metric})
    return model, gnn_scores(model, x, edge_index), (x, edge_index)


def run_experiment(
    cfg: ExperimentConfig, tracker: Tracker | None = None, graph: EllipticGraph | None = None
) -> RunOutcome:
    """Run one config. Pass ``graph`` to reuse data already loaded for the same data config."""
    tracker = tracker or Tracker(cfg.output_dir)
    run = tracker.start_run(cfg.name, dump_config(cfg))
    g = load_data(cfg) if graph is None else graph
    split = make_split(cfg, g)
    log.info("split sizes %s", split.sizes())

    graph_inputs = None
    if cfg.model.is_graph:
        model, scores, graph_inputs = _fit_graph(cfg, g, split, run)
    else:
        model, scores = _fit_tabular(cfg, g, split.train)

    y_val, s_val = g.y[split.val], scores[split.val]
    threshold = _choose_threshold(cfg, y_val, s_val)
    val_res = evaluate(
        y_val, s_val, g.time_step[split.val], threshold, cfg.eval.max_fpr, cfg.eval.shutdown_step
    )
    run.log_metrics({"threshold": threshold, **{f"val_{k}": v for k, v in val_res.summary.items()}})
    if not cfg.eval.use_test:
        tracker.finish_run(run)
        return RunOutcome(run.dir, threshold=threshold, test=None, val=val_res, scores=scores)
    if cfg.train.refit_on_val:
        model, scores = _fit_tabular(cfg, g, split.train | split.val)

    test_res = evaluate(
        g.y[split.test],
        scores[split.test],
        g.time_step[split.test],
        threshold,
        cfg.eval.max_fpr,
        cfg.eval.shutdown_step,
    )
    # production view: every test-period transaction is scored, including unlabelled ones
    in_test = step_mask(g.time_step, cfg.split.test_steps)
    run.log_metrics(
        {
            "test_alerts_all_nodes_per_step": float(np.sum(scores[in_test] >= threshold))
            / len(np.unique(g.time_step[in_test]))
        }
    )
    run.log_metrics({f"test_{k}": v for k, v in test_res.summary.items()})
    run.log_table(test_res.per_step, "per_step")

    split_name = np.full(g.num_nodes, "", dtype=object)
    split_name[split.train], split_name[split.val], split_name[split.test] = "train", "val", "test"
    run.log_table(
        pd.DataFrame(
            {
                "node": np.arange(g.num_nodes),
                "tx_id": g.tx_id,
                "time_step": g.time_step,
                "y": g.y,
                "split": split_name,
                "score": scores,
            }
        ),
        "scores",
    )
    plot_pr_curves(
        {cfg.name: (g.y[split.test], scores[split.test])}, run.path("plots", "pr_test.png")
    )
    plot_metric_by_step(
        {cfg.name: test_res.per_step},
        "f1",
        run.path("plots", "f1_by_step.png"),
        cfg.eval.shutdown_step,
    )
    plot_alert_volume(
        test_res.per_step, run.path("plots", "alerts_by_step.png"), cfg.eval.shutdown_step
    )

    if cfg.explain.top_k_alerts > 0:
        _explain(cfg, g, split, model, scores, threshold, run, graph_inputs)

    tracker.finish_run(run)
    return RunOutcome(
        run_dir=run.dir, threshold=threshold, test=test_res, val=val_res, scores=scores
    )


def _attributions_for(
    cfg: ExperimentConfig,
    model: Any,
    g: EllipticGraph,
    nodes: np.ndarray,
    graph_inputs: Any,
    run: Run,
) -> np.ndarray | None:
    if len(nodes) == 0:
        return None
    name = cfg.model.name
    if name in {"random_forest", "hist_gb"}:
        try:
            from amlgraph.explain.attributions import tree_shap_values

            vals, base = tree_shap_values(model, g.x[nodes])
            # SHAP explains the probability for a forest and the log-odds for boosting
            target = (
                predict_scores(model, g.x[nodes])
                if name == "random_forest"
                else model.decision_function(g.x[nodes])
            )
            gap = np.abs(vals.sum(axis=1) + base - target)
            run.log_metrics({"shap_max_additivity_error": float(gap.max())})
            return vals
        except ImportError:
            log.warning(
                "shap not installed (uv sync --extra explain); skipping feature attributions"
            )
            return None
    if name == "logreg":
        scaler, lr = model.steps[0][1], model.steps[-1][1]
        return np.asarray(scaler.transform(g.x[nodes]) * lr.coef_[0])
    if graph_inputs is not None:
        rows = [_gnn_importance(cfg, model, g, int(n), graph_inputs, cfg.seed) for n in nodes]
        _explainer_stability(cfg, model, g, nodes, graph_inputs, run)
        return np.vstack(rows)
    return None


def _gnn_importance(
    cfg: ExperimentConfig, model: Any, g: EllipticGraph, node: int, graph_inputs: Any, seed: int
) -> np.ndarray:
    """GNNExplainer feature importance, run on the node's own time step (no edges leave it)."""
    import torch

    from amlgraph.explain.attributions import gnn_explainer_masks

    x, edge_index = graph_inputs
    members, ei = subgraph(edge_index.numpy(), g.time_step == g.time_step[node])
    importance, _ = gnn_explainer_masks(
        model,
        x[torch.from_numpy(members)],
        torch.from_numpy(ei),
        int(np.searchsorted(members, node)),
        epochs=cfg.explain.gnn_explainer_epochs,
        seed=seed,
    )
    return importance


def _explainer_stability(
    cfg: ExperimentConfig,
    model: Any,
    g: EllipticGraph,
    nodes: np.ndarray,
    graph_inputs: Any,
    run: Run,
) -> None:
    k = cfg.explain.top_k_features
    rows = []
    for rank, node in enumerate(nodes[: cfg.explain.stability_alerts], start=1):
        imp = np.vstack(
            [
                _gnn_importance(cfg, model, g, int(node), graph_inputs, s)
                for s in cfg.explain.stability_seeds
            ]
        )
        overlap = top_feature_overlap(imp, k)
        for seed, row in zip(cfg.explain.stability_seeds, imp, strict=True):
            top = [g.feature_names[i] for i in np.argsort(-row, kind="stable")[:k]]
            rows.append(
                {
                    "rank": rank,
                    "seed": seed,
                    "top_features": ";".join(top),
                    "mean_jaccard": overlap,
                }
            )
    if rows:
        df = pd.DataFrame(rows)
        run.log_table(df, "explainer_stability")
        run.log_metrics({"explainer_mean_jaccard": float(df["mean_jaccard"].mean())})


def _explain(
    cfg: ExperimentConfig,
    g: EllipticGraph,
    split: TemporalSplit,
    model: Any,
    scores: np.ndarray,
    threshold: float,
    run: Run,
    graph_inputs: Any,
) -> None:
    candidates = step_mask(g.time_step, cfg.split.test_steps)  # unknown nodes included
    nodes = select_alerts(scores, threshold, candidates, top_k=cfg.explain.top_k_alerts)
    attrs = _attributions_for(cfg, model, g, nodes, graph_inputs, run)
    known = labels_known_at(g.y, g.time_step, cfg.split.val_steps[1])
    reports = []
    for rank, node in enumerate(nodes, start=1):
        feats: list[FeatureContribution] = []
        if attrs is not None:
            feats = top_k_features(
                attrs[rank - 1], g.x[node], g.feature_names, cfg.explain.top_k_features
            )
        nb = neighbourhood_summary(int(node), g.edge_index, known, scores)
        reports.append(
            build_alert_report(
                node=int(node),
                rank=rank,
                tx_id=int(g.tx_id[node]),
                time_step=int(g.time_step[node]),
                model_name=cfg.model.name,
                score=float(scores[node]),
                threshold=threshold,
                top_features=feats,
                neighbourhood=nb,
            )
        )
    write_reports(reports, run.path("alerts", "index.csv").parent)
    run.log_metrics(
        {
            "n_alerts_reported": len(reports),
            "n_alerts_on_unknown": int(np.sum(g.y[nodes] == UNKNOWN)) if len(nodes) else 0,
        }
    )
