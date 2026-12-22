"""PLUMBING: plots for the README and the write-up. Uses the non-interactive Agg backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from amlgraph import SHUTDOWN_STEP


def _save(fig: plt.Figure, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_pr_curves(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    path: str | Path,
    title: str = "Illicit class PR curve",
) -> Path:
    """``curves`` maps model name -> (y_true, scores)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    base = None
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=name)
        base = float(np.mean(y))
    if base is not None:
        ax.axhline(base, ls="--", c="grey", lw=1, label=f"prevalence {base:.3f}")
    ax.set_xlabel("Recall (illicit)")
    ax.set_ylabel("Precision (illicit)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, path)


def plot_metric_by_step(
    per_step: Mapping[str, pd.DataFrame],
    metric: str,
    path: str | Path,
    shutdown_step: int = SHUTDOWN_STEP,
) -> Path:
    """``per_step`` maps model name -> DataFrame with columns ``time_step`` and ``metric``."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, df in per_step.items():
        ax.plot(df["time_step"], df[metric], marker="o", ms=3, label=name)
    ax.axvline(
        shutdown_step, ls="--", c="red", lw=1, label=f"dark market shutdown (t={shutdown_step})"
    )
    ax.set_xlabel("Time step")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by test time step")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_alert_volume(
    per_step: pd.DataFrame,
    path: str | Path,
    shutdown_step: int = SHUTDOWN_STEP,
    title: str = "Alert volume per time step",
) -> Path:
    """Bars: alerts raised per step, split into true and false positives.

    Expects columns ``time_step``, ``n_alerts``, ``n_true_alerts``.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    t = per_step["time_step"].to_numpy()
    tp = per_step["n_true_alerts"].to_numpy()
    fp = per_step["n_alerts"].to_numpy() - tp
    ax.bar(t, tp, label="true illicit")
    ax.bar(t, fp, bottom=tp, label="false alerts")
    ax.axvline(shutdown_step, ls="--", c="red", lw=1)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Alerts")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_class_balance(summary_by_step: pd.DataFrame, path: str | Path) -> Path:
    """Stacked counts per step from ``EllipticGraph.summary_by_step()``."""
    fig, ax = plt.subplots(figsize=(8, 4))
    t = summary_by_step["time_step"]
    ax.bar(t, summary_by_step["licit"], label="licit")
    ax.bar(t, summary_by_step["illicit"], bottom=summary_by_step["licit"], label="illicit")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Labelled transactions")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_training_history(history: pd.DataFrame, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["epoch"], history["train_loss"], label="train loss")
    ax2 = ax.twinx()
    ax2.plot(history["epoch"], history["val_metric"], c="tab:orange", label="val metric")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax2.set_ylabel("Validation metric")
    return _save(fig, path)
