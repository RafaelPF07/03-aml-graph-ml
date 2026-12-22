"""CORE (Rafael writes): the evaluation metrics compliance teams care about.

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


@dataclass
class EvaluationResult:
    summary: dict[str, float]  # keys listed in ``evaluate``
    per_step: pd.DataFrame  # one row per time step, columns listed in ``alert_volume_by_step``
    threshold: float
    extra: dict[str, float] = field(default_factory=dict)


def illicit_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Precision, recall, F1 for the illicit class. Returns keys "precision", "recall", "f1".

    Define 0/0 as 0.0 (no alerts -> precision 0, no illicit -> recall 0). Do not use sklearn
    here; write the confusion counts yourself. Tests compare against sklearn.
    """
    raise NotImplementedError("Rafael: count TP, FP, FN with boolean masks, guard zero division")


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (step-wise PR-AUC, the sklearn definition, no interpolation).

    Hints: sort by score descending; cumulative TP and FP give precision and recall at each
    cut; handle tied scores by evaluating only at the last index of each tie block.
    Must match ``sklearn.metrics.average_precision_score`` to 1e-9.
    """
    raise NotImplementedError("Rafael: sort desc, cumsum TP/FP, sum (delta recall) * precision")


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Recall at the operating point chosen by ``thresholds.threshold_at_fpr`` on the SAME data.

    This is an oracle number (threshold picked on the data it is measured on). Report it next
    to the honest number: recall on test at the threshold chosen on validation.
    """
    raise NotImplementedError("Rafael: t = threshold_at_fpr(...); return recall at t")


def alert_volume_by_step(
    time_step: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> pd.DataFrame:
    """One row per time step present in ``time_step``, sorted by step, with columns:

    time_step, n_labelled, n_illicit, n_alerts, n_true_alerts, precision, recall, f1

    ``n_alerts`` counts alerts among labelled nodes only. In production you would also count
    alerts on unknown nodes; ``evaluate`` reports that separately if given.
    Hint: build a DataFrame and use groupby, or loop over np.unique(time_step).
    """
    raise NotImplementedError("Rafael: group by time step and reuse illicit_prf per group")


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
    """
    raise NotImplementedError("Rafael: combine the functions above into an EvaluationResult")
