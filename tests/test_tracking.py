"""PLUMBING tests: run folders and leaderboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from amlgraph.tracking import Tracker


def test_run_lifecycle(tmp_path: Path) -> None:
    tr = Tracker(tmp_path)
    run = tr.start_run("rf", {"a": 1})
    assert (run.dir / "config.json").exists()
    run.log_metrics({"test_f1": 0.5})
    run.log_metrics({"test_pr_auc": 0.7})
    run.log_table(pd.DataFrame({"t": [1, 2]}), "per_step")
    tr.finish_run(run)
    metrics = json.loads((run.dir / "metrics.json").read_text())
    assert metrics == {"test_f1": 0.5, "test_pr_auc": 0.7}
    assert (run.dir / "per_step.csv").exists()
    board = tr.leaderboard()
    assert len(board) == 1 and board.loc[0, "test_f1"] == 0.5


def test_two_runs_same_second_get_distinct_dirs(tmp_path: Path) -> None:
    tr = Tracker(tmp_path)
    a = tr.start_run("x", {})
    b = tr.start_run("x", {})
    assert a.dir != b.dir
    tr.finish_run(a)
    tr.finish_run(b)
    assert len(tr.leaderboard()) == 2
