"""PLUMBING: turn saved run folders into the tables and figures in ``reports/``.

Every number comes from a ``metrics.json`` written by ``run_experiment``. Runs with the same name
are treated as seeds of one experiment and reported as mean and sample standard deviation. If a
(name, seed) pair was run more than once, the latest run is used and a warning is logged.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph.plotting import plot_alert_volume, plot_metric_by_step, plot_pr_curves

log = logging.getLogger(__name__)

COLUMNS = {
    "test_pr_auc": "PR-AUC",
    "test_recall_at_fpr": "Recall@1%FPR (oracle)",
    "test_recall": "Recall (val threshold)",
    "test_fpr": "Realised FPR",
    "test_precision": "Precision",
    "test_f1": "F1",
    "test_f1_pre_shutdown": "F1 35-42",
    "test_f1_post_shutdown": "F1 43-49",
    "test_pr_auc_pre_shutdown": "PR-AUC 35-42",
    "test_pr_auc_post_shutdown": "PR-AUC 43-49",
    "test_alerts_per_step_mean": "Alerts/step (labelled)",
    "test_alerts_all_nodes_per_step": "Alerts/step (all nodes)",
    "val_pr_auc": "Val PR-AUC",
}


def load_runs(runs_dir: str | Path) -> pd.DataFrame:
    """One row per (name, seed) with its run folder and metrics."""
    rows = []
    for metrics_path in sorted(Path(runs_dir).glob("*/metrics.json")):
        meta = json.loads((metrics_path.parent / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "name": meta["run_name"],
                "seed": meta["config"]["seed"],
                "test_steps": "-".join(map(str, meta["config"]["split"]["test_steps"])),
                "git_commit": meta["git_commit"],
                "run_dir": metrics_path.parent.name,
                **metrics,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    repeated = df.duplicated(["name", "seed"], keep="last")
    if repeated.any():
        log.warning("ignoring older duplicates: %s", df.loc[repeated, "run_dir"].tolist())
    return df[~repeated].reset_index(drop=True)


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std over seeds for every experiment name, best validation PR-AUC first."""
    cols = [c for c in COLUMNS if c in runs.columns]
    grouped = runs.groupby("name")
    out = pd.concat(
        [grouped[cols].mean().add_suffix("_mean"), grouped[cols].std().add_suffix("_std")], axis=1
    )
    out.insert(0, "n_seeds", grouped["seed"].nunique())
    out.insert(1, "seeds", grouped["seed"].agg(lambda s: " ".join(map(str, sorted(s)))))
    return out.sort_values("val_pr_auc_mean", ascending=False).reset_index()


def to_markdown(table: pd.DataFrame) -> str:
    cols = [c for c in COLUMNS if f"{c}_mean" in table.columns]
    lines = [
        "| Experiment | Seeds | " + " | ".join(COLUMNS[c] for c in cols) + " |",
        "|---|---|" + "---:|" * len(cols),
    ]
    for _, row in table.iterrows():
        cells = []
        for c in cols:
            mean, std = row[f"{c}_mean"], row[f"{c}_std"]
            digits = 1 if "alerts" in c else 4 if c == "test_fpr" else 3
            cell = "n/a" if np.isnan(mean) else f"{mean:.{digits}f}"
            cells.append(cell if np.isnan(std) else f"{cell} ± {std:.{digits}f}")
        lines.append(f"| {row['name']} | {row['seeds']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def mean_per_step(runs_dir: str | Path, runs: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per-step table of one experiment averaged over its seeds."""
    dirs = runs.loc[runs["name"] == name, "run_dir"]
    frames = [pd.read_csv(Path(runs_dir) / d / "per_step.csv") for d in dirs]
    return pd.concat(frames).groupby("time_step", as_index=False).mean()


def write_figures(
    runs_dir: str | Path, runs: pd.DataFrame, names: list[str], out: Path
) -> list[Path]:
    """The three README figures for ``names`` (first name = the model shown for alert volume)."""
    curves = {}
    for name in names:
        first = runs[runs["name"] == name].sort_values("seed").iloc[0]
        s = pd.read_csv(
            Path(runs_dir) / first["run_dir"] / "scores.csv", usecols=["y", "split", "score"]
        )
        s = s[s["split"] == "test"]
        curves[f"{name} (seed {first['seed']})"] = (s["y"].to_numpy(), s["score"].to_numpy())
    steps = {name: mean_per_step(runs_dir, runs, name) for name in names}
    return [
        plot_pr_curves(curves, out / "pr_curves.png", "Illicit class PR curve, test steps 35-49"),
        plot_metric_by_step(steps, "f1", out / "f1_by_step.png"),
        plot_metric_by_step(steps, "recall", out / "recall_by_step.png"),
        plot_alert_volume(
            steps[names[0]],
            out / "alert_volume.png",
            title=f"{names[0]}: alerts on labelled transactions per step (mean over seeds)",
        ),
    ]


def write_summary(
    runs_dir: str | Path, out_dir: str | Path, figure_names: list[str] | None = None
) -> list[Path]:
    """Write results.csv/.md, runs.csv, walkforward.csv/.md and the figures. Returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    tables = {"results": Path(runs_dir), "walkforward": Path(runs_dir) / "walkforward"}
    for stem, folder in tables.items():
        runs = load_runs(folder)
        if runs.empty:
            continue
        table = aggregate(runs)
        if stem == "walkforward":
            table = table.sort_values("name")
        csv_path, md_path = out / f"{stem}.csv", out / f"{stem}.md"
        table.round(5).to_csv(csv_path, index=False)
        md_path.write_text(to_markdown(table), encoding="utf-8")
        runs_path = out / f"{stem}_runs.csv"
        runs.round(5).to_csv(runs_path, index=False)
        written += [csv_path, md_path, runs_path]
        if stem == "results":
            names = figure_names or table["name"].head(3).tolist()
            written += write_figures(folder, runs, names, out)
    return written
