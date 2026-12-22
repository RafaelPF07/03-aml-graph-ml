"""End-to-end tests on synthetic data. They exercise every core module."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amlgraph.cli import main
from amlgraph.config import ExperimentConfig
from amlgraph.data import subgraph, to_undirected
from amlgraph.pipeline import load_data, run_experiment
from amlgraph.tracking import Tracker


def _cfg(model: str, tmp_path: Path, **model_params: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": f"smoke_{model}",
            "seed": 0,
            "output_dir": str(tmp_path / "runs"),
            "data": {"source": "synthetic", "synthetic_steps": 49, "synthetic_nodes_per_step": 30},
            "model": {"name": model, "params": model_params},
            "train": {"epochs": 40, "patience": 20, "loss": "weighted_bce"},
            "eval": {"max_fpr": 0.05},
            "explain": {"top_k_alerts": 3, "gnn_explainer_epochs": 5},
        }
    )


@pytest.mark.parametrize("model", ["logreg", "random_forest"])
def test_tabular_end_to_end(model: str, tmp_path: Path) -> None:
    cfg = _cfg(model, tmp_path, **({"n_estimators": 20} if model == "random_forest" else {}))
    out = run_experiment(cfg, Tracker(cfg.output_dir))
    assert out.test.summary["pr_auc"] > 0.3
    assert (out.run_dir / "per_step.csv").exists()
    assert (out.run_dir / "alerts" / "index.csv").exists()
    assert (out.run_dir / "plots" / "f1_by_step.png").exists()


@pytest.mark.graph
def test_gcn_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch_geometric")
    cfg = _cfg("gcn", tmp_path, hidden=16)
    out = run_experiment(cfg, Tracker(cfg.output_dir))
    assert (out.run_dir / "history.csv").exists()
    assert out.test.summary["pr_auc"] > 0.2


@pytest.mark.graph
@pytest.mark.parametrize("model", ["gcn", "scratch_gcn", "sage", "gat"])
def test_test_period_cannot_influence_training(model: str, tmp_path: Path) -> None:
    """Scramble every test-period feature and label: train and validation scores must not move."""
    pytest.importorskip("torch_geometric")
    cfg = _cfg(model, tmp_path, hidden=8)
    cfg.explain.top_k_alerts = 0
    cfg.train.epochs = 5
    g = load_data(cfg)
    late = g.time_step > cfg.split.val_steps[1]
    rng = np.random.default_rng(0)
    x, y = g.x.copy(), g.y.copy()
    x[late] = rng.normal(size=x[late].shape) * 100
    y[late] = rng.permutation(y[late])
    a = run_experiment(cfg, graph=g)
    b = run_experiment(cfg, graph=replace(g, x=x, y=y))
    np.testing.assert_allclose(a.scores[~late], b.scores[~late], rtol=1e-5)
    assert a.threshold == pytest.approx(b.threshold, rel=1e-5)


@pytest.mark.graph
def test_time_step_subgraph_gives_full_graph_scores(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from amlgraph.models.gnn import build_graph_model

    g = load_data(_cfg("gcn", tmp_path))
    model = build_graph_model("gcn", g.x.shape[1], {"hidden": 8}).eval()
    ei = to_undirected(g.edge_index)
    nodes, sub = subgraph(ei, g.time_step == 7)
    x = torch.from_numpy(g.x)
    full = model(x, torch.from_numpy(ei))[torch.from_numpy(nodes)]
    torch.testing.assert_close(model(x[torch.from_numpy(nodes)], torch.from_numpy(sub)), full)


@pytest.mark.graph
def test_explainer_stability_table(tmp_path: Path) -> None:
    pytest.importorskip("torch_geometric")
    cfg = _cfg("gcn", tmp_path, hidden=8)
    cfg.explain.stability_alerts = 2
    out = run_experiment(cfg)
    df = pd.read_csv(out.run_dir / "explainer_stability.csv")
    assert len(df) == 2 * 3
    assert df["mean_jaccard"].between(0, 1).all()


def test_shap_additivity_is_logged(tmp_path: Path) -> None:
    pytest.importorskip("shap")
    for model in ("random_forest", "hist_gb"):
        cfg = _cfg(model, tmp_path)
        out = run_experiment(cfg)
        metrics = json.loads((out.run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["shap_max_additivity_error"] < 1e-4


def test_tuning_run_never_touches_test(tmp_path: Path) -> None:
    cfg = _cfg("logreg", tmp_path)
    cfg.eval.use_test = False
    out = run_experiment(cfg)
    assert out.test is None
    metrics = json.loads((out.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "val_pr_auc" in metrics
    assert not any(k.startswith("test_") for k in metrics)
    assert not (out.run_dir / "scores.csv").exists()


def test_refit_on_val_keeps_validation_metrics_honest(tmp_path: Path) -> None:
    cfg = _cfg("random_forest", tmp_path, n_estimators=10)
    cfg.eval.threshold_rule = "fixed_0.5"
    cfg.explain.top_k_alerts = 0
    plain = run_experiment(cfg)
    cfg.train.refit_on_val = True
    refit = run_experiment(cfg)
    # validation metrics are taken before the refit
    assert refit.val.summary == pytest.approx(plain.val.summary, nan_ok=True)
    assert not np.allclose(refit.scores, plain.scores)


def test_walk_forward_then_summarise(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs, out = tmp_path / "runs", tmp_path / "reports"
    smoke = str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
    small = [f"output_dir={runs.as_posix()}", "model.params.n_estimators=5"]
    assert main(["run", smoke, "--seeds", "0", "1", "--set", *small]) == 0
    assert main(["walkforward", smoke, "--folds", "1", "2", "--set", *small]) == 0
    assert main(["walkforward", smoke, "--folds", "3", "4", "5", "--set", *small]) == 0
    assert main(["summarise", "--runs-dir", str(runs), "--out", str(out)]) == 0
    capsys.readouterr()
    main_table = pd.read_csv(out / "results.csv")
    assert main_table["n_seeds"].tolist() == [2]
    assert len(pd.read_csv(out / "walkforward.csv")) == 5
    assert "smoke_rf" in (out / "results.md").read_text(encoding="utf-8")
