"""PLUMBING tests: plots render to files (smoke only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph import plotting


def test_plots_write_files(tmp_path: Path, scored_example, tiny_graph) -> None:  # type: ignore[no-untyped-def]
    y, s = scored_example
    per_step = pd.DataFrame(
        {
            "time_step": np.arange(35, 50),
            "f1": np.linspace(0.8, 0.2, 15),
            "n_alerts": np.full(15, 10),
            "n_true_alerts": np.arange(15) % 10,
        }
    )
    hist = pd.DataFrame(
        {"epoch": [1, 2, 3], "train_loss": [1.0, 0.8, 0.7], "val_metric": [0.3, 0.4, 0.45]}
    )
    paths = [
        plotting.plot_pr_curves({"m": (y, s)}, tmp_path / "pr.png"),
        plotting.plot_metric_by_step({"m": per_step}, "f1", tmp_path / "f1.png"),
        plotting.plot_alert_volume(per_step, tmp_path / "alerts.png"),
        plotting.plot_class_balance(tiny_graph.summary_by_step(), tmp_path / "bal.png"),
        plotting.plot_training_history(hist, tmp_path / "sub" / "hist.png"),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000
