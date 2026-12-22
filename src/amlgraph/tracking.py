"""PLUMBING: minimal local experiment tracking (one folder per run + a leaderboard CSV).

Layout::

    runs/
      leaderboard.csv                     one row per finished run
      20261021-143000_rf_all/
        config.json
        metrics.json                      final summary metrics
        history.csv                       per-epoch training history (GNNs)
        per_step.csv                      metrics and alert volume per test time step
        scores.csv                        node-level scores on val/test (for re-thresholding)
        plots/*.png
        alerts/*.md                       per-alert explanation reports
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


@dataclass
class Run:
    name: str
    dir: Path
    config: dict[str, Any]
    metrics: dict[str, float] = field(default_factory=dict)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics.update({k: _to_builtin(v) for k, v in metrics.items()})
        (self.dir / "metrics.json").write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")

    def log_table(self, df: pd.DataFrame, name: str) -> Path:
        path = self.dir / f"{name}.csv"
        df.to_csv(path, index=False)
        return path

    def path(self, *parts: str) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def _to_builtin(v: Any) -> Any:
    if hasattr(v, "item"):
        return v.item()
    return v


class Tracker:
    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def start_run(self, name: str, config: dict[str, Any]) -> Run:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = self.base_dir / f"{stamp}_{name}"
        i = 1
        while run_dir.exists():
            run_dir = self.base_dir / f"{stamp}_{name}_{i}"
            i += 1
        run_dir.mkdir(parents=True)
        meta = {"run_name": name, "started": stamp, "git_commit": _git_commit(), "config": config}
        (run_dir / "config.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        return Run(name=name, dir=run_dir, config=config)

    def finish_run(self, run: Run) -> None:
        row = {
            "run_dir": run.dir.name,
            "name": run.name,
            "seed": run.config.get("seed"),
            **run.metrics,
        }
        board = self.base_dir / "leaderboard.csv"
        new = pd.DataFrame([row])
        if board.exists():
            new = pd.concat([pd.read_csv(board), new], ignore_index=True)
        new.to_csv(board, index=False)

    def leaderboard(self) -> pd.DataFrame:
        board = self.base_dir / "leaderboard.csv"
        return pd.read_csv(board) if board.exists() else pd.DataFrame()
