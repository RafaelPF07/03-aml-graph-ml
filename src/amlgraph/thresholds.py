"""CORE (implemented by Claude at Rafael's request, see docs/DECISIONS.md D7): turning scores into alerts.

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


def counts_at_cutoffs(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alert counts at every distinct score, highest cut-off first.

    Returns ``(cutoffs, tp, fp)``: alerting on ``score >= cutoffs[i]`` catches ``tp[i]`` illicit
    and ``fp[i]`` licit nodes. Tied scores collapse into one row, because a threshold can only
    take the whole tie block or none of it.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"y_true {y.shape} and scores {s.shape} differ in shape")
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    if s.size == 0:
        return s, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    block_end = np.append(np.flatnonzero(np.diff(s)), s.size - 1)
    tp = np.cumsum(y == 1)[block_end]
    fp = np.cumsum(y == 0)[block_end]
    return s[block_end], tp, fp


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

    With n_neg licit nodes, at most k = floor(max_fpr * n_neg) may be alerted. The (k+1)-th
    highest licit score is therefore the first one that must stay below t, so t is the next
    float above it. If other licit nodes tie with it they stay below t too, which is why ties
    can only make the realised FPR smaller than the budget, never larger.
    """
    if not 0.0 < max_fpr < 1.0:
        raise ValueError(f"max_fpr must be in (0, 1), got {max_fpr}")
    licit = np.asarray(scores, dtype=np.float64)[np.asarray(y_true) == 0]
    if licit.size == 0:
        raise ValueError("y_true has no licit nodes, so FPR is undefined")
    # 1e-9 absorbs float error: 0.29 * 100 is 28.999999999999996, but the budget is 29
    k = int(np.floor(max_fpr * licit.size + 1e-9))
    first_excluded = np.sort(licit)[::-1][k]  # k < n_neg because max_fpr < 1
    return float(np.nextafter(first_excluded, np.inf))


def threshold_max_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises illicit-class F1 on the given data.

    Only observed scores need checking: between two of them the alert set does not change.
    Uses F1 = 2TP / (2TP + FP + FN) = 2TP / (alerts + n_pos). If several cut-offs tie for the
    best F1, the highest one (fewest alerts) wins.
    """
    n_pos = int(np.sum(np.asarray(y_true) == 1))
    if n_pos == 0:
        raise ValueError("y_true has no illicit nodes, so F1 is 0 at every threshold")
    cutoffs, tp, fp = counts_at_cutoffs(y_true, scores)
    f1 = 2 * tp / (tp + fp + n_pos)
    return float(cutoffs[np.argmax(f1)])


def threshold_for_budget(scores: np.ndarray, budget: int) -> float:
    """Threshold that raises at most ``budget`` alerts on ``scores`` (an analyst capacity limit).

    With ties at the cut-off, return a threshold that raises FEWER than ``budget`` alerts rather
    than more. ``budget >= len(scores)`` alerts everything (return min(scores)); ``budget == 0``
    returns a value above max(scores).
    """
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    s = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    if s.size == 0:
        raise ValueError("scores is empty")
    if budget >= s.size:
        return float(s[-1])
    # s[budget] is the first score that must NOT be alerted; its whole tie block goes with it
    return float(np.nextafter(s[budget], np.inf))


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """PLUMBING helper: alert flags as int 0/1."""
    return (np.asarray(scores) >= threshold).astype(np.int64)
