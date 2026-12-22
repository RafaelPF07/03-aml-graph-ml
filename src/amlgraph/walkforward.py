"""PLUMBING: walk-forward evaluation. One config, retrained on an expanding window of time steps.

This is a separate experiment from the fixed 35-49 test. It answers "what if the model were
retrained every few periods?", including retraining on labels from after the step-43 shutdown.
Each fold is an ordinary run with its own folder, threshold (from its own validation block) and
metrics, so nothing here is fitted on the steps it is scored on.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from amlgraph.config import ExperimentConfig
from amlgraph.data import EllipticGraph
from amlgraph.pipeline import RunOutcome, load_data, run_experiment
from amlgraph.splits import expanding_window_splits
from amlgraph.tracking import Tracker

log = logging.getLogger(__name__)


def walk_forward(
    cfg: ExperimentConfig,
    tracker: Tracker | None = None,
    graph: EllipticGraph | None = None,
    only: Sequence[int] | None = None,
) -> list[RunOutcome]:
    """Run ``cfg`` once per expanding-window fold. Run names end in ``_wf<first>-<last>``.

    ``only`` limits the run to some folds, counted from 1.
    """
    g = load_data(cfg) if graph is None else graph
    tracker = tracker or Tracker(Path(cfg.output_dir) / "walkforward")
    outcomes = []
    for i, fold in enumerate(expanding_window_splits(g.time_step, g.y), start=1):
        if only and i not in only:
            continue
        lo, hi = fold.test_steps
        log.info("fold: train %s val %s test %s", fold.train_steps, fold.val_steps, (lo, hi))
        split = cfg.split.model_copy(
            update={
                "train_steps": fold.train_steps,
                "val_steps": fold.val_steps,
                "test_steps": fold.test_steps,
            }
        )
        explain = cfg.explain.model_copy(update={"top_k_alerts": 0})
        fold_cfg = cfg.model_copy(
            update={"name": f"{cfg.name}_wf{lo}-{hi}", "split": split, "explain": explain}
        )
        outcomes.append(run_experiment(fold_cfg, tracker, graph=g))
    return outcomes
