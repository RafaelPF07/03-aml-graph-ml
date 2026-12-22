"""CORE (implemented by Claude at Rafael's request, see docs/DECISIONS.md D7): the evaluation metrics compliance teams care about.

Positive class = illicit (1). All functions take only labelled nodes (0/1): the caller filters
out unknowns with the split mask before calling.

Why not accuracy or ROC-AUC: with ~10% illicit among labelled nodes, predicting "licit" for
everything gives ~90% accuracy. ROC-AUC averages over FPRs a bank would never operate at.
PR-AUC and recall at a fixed low FPR describe the region that matters.

Definitions:
    precision = TP / (TP + FP)          (share of alerts that are real)
    recall    = TP / (TP + FN)          (share of illicit activity caught)
    F1        = 2PR / (P + R)
    PR-AUC    = average precision = sum_k (R_k - R_{k-1}) * P_k   over thresholds sorted desc
    recall@FPR=x = recall at the lowest threshold whose FPR <= x
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from amlgraph.thresholds import apply_threshold, counts_at_cutoffs, threshold_at_fpr


@dataclass
class EvaluationResult:
    summary: dict[str, float]  # keys listed in ``evaluate``
    per_step: pd.DataFrame  # one row per time step, columns listed in ``alert_volume_by_step``
    threshold: float
    extra: dict[str, float] = field(default_factory=dict)


def illicit_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Precision, recall, F1 for the illicit class. Returns keys "precision", "recall", "f1".

    0/0 is defined as 0.0 (no alerts -> precision 0, no illicit -> recall 0). No sklearn here;
    the tests compare against it.
    """
    illicit = np.asarray(y_true) == 1
    alerted = np.asarray(y_pred) == 1
    tp = int(np.sum(illicit & alerted))
    fp = int(np.sum(~illicit & alerted))
    fn = int(np.sum(illicit & ~alerted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0  # same as 2PR / (P + R)
    return {"precision": precision, "recall": recall, "f1": f1}


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (step-wise PR-AUC, the sklearn definition, no interpolation).

    Each distinct score is one cut-off. Moving down a cut-off adds some recall, and that slice of
    recall is credited with the precision at the new cut-off. Tied scores are evaluated only at
    the end of their block, otherwise the result would depend on the order of equal scores.
    Matches ``sklearn.metrics.average_precision_score`` to 1e-9. Returns 0.0 with no illicit node.
    """
    n_pos = int(np.sum(np.asarray(y_true) == 1))
    if n_pos == 0:
        return 0.0
    _, tp, fp = counts_at_cutoffs(y_true, scores)
    precision = tp / (tp + fp)
    delta_recall = np.diff(tp, prepend=0) / n_pos
    return float(np.sum(delta_recall * precision))


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Recall at the operating point chosen by ``thresholds.threshold_at_fpr`` on the SAME data.

    This is an oracle number (threshold picked on the data it is measured on). Report it next
    to the honest number: recall on test at the threshold chosen on validation.
    """
    t = threshold_at_fpr(y_true, scores, max_fpr)
    return illicit_prf(y_true, apply_threshold(scores, t))["recall"]


def alert_volume_by_step(
    time_step: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> pd.DataFrame:
    """One row per time step present in ``time_step``, sorted by step, with columns:

    time_step, n_labelled, n_illicit, n_alerts, n_true_alerts, precision, recall, f1

    ``n_alerts`` counts alerts among labelled nodes only. In production you would also count
    alerts on unknown nodes; ``pipeline.run_experiment`` logs that separately.
    """
    rows = []
    for step in np.unique(time_step):
        m = time_step == step
        y, pred = y_true[m], y_pred[m]
        rows.append(
            {
                "time_step": int(step),
                "n_labelled": int(m.sum()),
                "n_illicit": int(np.sum(y == 1)),
                "n_alerts": int(np.sum(pred == 1)),
                "n_true_alerts": int(np.sum((y == 1) & (pred == 1))),
                **illicit_prf(y, pred),
            }
        )
    return pd.DataFrame(rows)


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    time_step: np.ndarray,
    threshold: float,
    max_fpr: float = 0.01,
    shutdown_step: int = 43,
) -> EvaluationResult:
    """Full evaluation of one model on one split, at a threshold chosen elsewhere.

    ``summary`` must contain at least:
      precision, recall, f1               at ``threshold``
      pr_auc
      recall_at_fpr                       oracle, at ``max_fpr``
      fpr                                 realised FPR at ``threshold``
      alerts_total, alerts_per_step_mean
      f1_pre_shutdown, f1_post_shutdown   F1 on steps < shutdown_step and >= shutdown_step
                                          (NaN if a side has no data)
    and also recall and PR-AUC on each side of the shutdown. PR-AUC is threshold-free, so it
    separates "the ranking got worse" from "the frozen threshold no longer fits".
    """
    y_true, scores, time_step = np.asarray(y_true), np.asarray(scores), np.asarray(time_step)
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("evaluate needs labelled nodes only (0/1); filter out unknowns first")
    y_pred = apply_threshold(scores, threshold)
    per_step = alert_volume_by_step(time_step, y_true, y_pred)
    licit = y_true == 0

    summary: dict[str, float] = {
        **illicit_prf(y_true, y_pred),
        "pr_auc": pr_auc(y_true, scores),
        "recall_at_fpr": recall_at_fpr(y_true, scores, max_fpr),
        "fpr": float(np.mean(y_pred[licit])) if licit.any() else float("nan"),
        "alerts_total": int(y_pred.sum()),
        "alerts_per_step_mean": float(per_step["n_alerts"].mean()),
    }
    for side, m in (("pre", time_step < shutdown_step), ("post", time_step >= shutdown_step)):
        if m.any():
            prf = illicit_prf(y_true[m], y_pred[m])
            f1, recall, ap = prf["f1"], prf["recall"], pr_auc(y_true[m], scores[m])
        else:
            f1 = recall = ap = float("nan")
        summary[f"f1_{side}_shutdown"] = f1
        summary[f"recall_{side}_shutdown"] = recall
        summary[f"pr_auc_{side}_shutdown"] = ap
    return EvaluationResult(summary=summary, per_step=per_step, threshold=threshold)
