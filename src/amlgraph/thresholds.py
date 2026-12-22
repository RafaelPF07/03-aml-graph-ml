"""CORE (Rafael writes): turning scores into alerts.

A model outputs a score per transaction. Compliance does not act on scores; it acts on alerts.
The threshold sets the trade-off between missed illicit activity (recall) and analyst workload
(false alerts). Choose the threshold on VALIDATION data, then freeze it and apply it to test.
Choosing it on test is leakage and is the most common mistake in Elliptic write-ups.

Conventions: higher score = more suspicious. A node is alerted when ``score >= threshold``.

Definitions (positives = illicit):
    FPR(t)    = #{licit with score >= t} / #licit
    recall(t) = #{illicit with score >= t} / #illicit
"""

from __future__ import annotations

import numpy as np


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold whose FPR on (y_true, scores) is <= ``max_fpr``.

    Lowest such threshold = highest recall you can get within the false-positive budget.

    Requirements (tests check these):
    - the returned t satisfies FPR(t) <= max_fpr on the given data;
    - recall(t) is the best recall any threshold can reach while keeping FPR <= max_fpr
      (the test brute-forces every candidate threshold to check this);
    - ties: every node with score >= t is alerted, so if several licit nodes share a score you
      may have to step above that score;
    - if the budget allows zero false alerts, t must sit strictly above the highest licit score;
    - raise ValueError if y_true has no negatives or max_fpr is not in (0, 1).

    Hints: sort licit scores in descending order. With n_neg licit nodes you may alert at most
    k = floor(max_fpr * n_neg) of them. Think about what threshold sits just above the
    (k+1)-th highest licit score, and then about ties. ``np.nextafter`` is your friend.
    """
    raise NotImplementedError("Rafael: use sorted licit scores and the allowed count k")


def threshold_max_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises illicit-class F1 on the given data.

    Hint: ``sklearn.metrics.precision_recall_curve`` returns thresholds aligned with
    precision[:-1] and recall[:-1]. Watch the off-by-one.
    """
    raise NotImplementedError("Rafael: scan PR-curve thresholds and pick argmax F1")


def threshold_for_budget(scores: np.ndarray, budget: int) -> float:
    """Threshold that raises at most ``budget`` alerts on ``scores`` (an analyst capacity limit).

    With ties at the cut-off, return a threshold that raises FEWER than ``budget`` alerts rather
    than more. ``budget >= len(scores)`` alerts everything (return min(scores)); ``budget == 0``
    returns a value above max(scores).
    """
    raise NotImplementedError("Rafael: sort scores descending and handle ties at position budget")


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """PLUMBING helper: alert flags as int 0/1."""
    return (np.asarray(scores) >= threshold).astype(np.int64)
