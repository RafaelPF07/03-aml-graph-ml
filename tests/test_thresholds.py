"""CORE tests for amlgraph.thresholds."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score

from amlgraph.thresholds import (
    apply_threshold,
    counts_at_cutoffs,
    threshold_at_fpr,
    threshold_for_budget,
    threshold_max_f1,
)

pytestmark = pytest.mark.core


def _fpr_recall(y: np.ndarray, s: np.ndarray, t: float) -> tuple[float, float]:
    a = s >= t
    return float(a[y == 0].mean()), float(a[y == 1].mean())


def _best_recall_brute(y: np.ndarray, s: np.ndarray, max_fpr: float) -> float:
    best = 0.0
    for t in np.append(np.unique(s), np.inf):
        fpr, rec = _fpr_recall(y, s, t)
        if fpr <= max_fpr:
            best = max(best, rec)
    return best


@pytest.mark.parametrize("max_fpr", [0.001, 0.01, 0.05, 0.2])
def test_fpr_budget_respected_and_recall_optimal(scored_example, max_fpr: float) -> None:  # type: ignore[no-untyped-def]
    y, s = scored_example
    t = threshold_at_fpr(y, s, max_fpr)
    fpr, rec = _fpr_recall(y, s, t)
    assert fpr <= max_fpr + 1e-12
    assert rec == pytest.approx(_best_recall_brute(y, s, max_fpr))


def test_fpr_with_ties() -> None:
    # 10 licit, 1 false alert allowed, but two licit nodes tie at 0.9
    y = np.array([0] * 10 + [1, 1])
    s = np.array([0.9, 0.9] + [0.1] * 8 + [0.9, 0.5])
    t = threshold_at_fpr(y, s, 0.1)
    fpr, _ = _fpr_recall(y, s, t)
    assert fpr == 0.0
    assert t > 0.9


def test_zero_budget_above_max_licit() -> None:
    y = np.array([0, 0, 1])
    s = np.array([0.2, 0.3, 0.9])
    t = threshold_at_fpr(y, s, 0.1)
    assert 0.3 < t <= 0.9


def test_fpr_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        threshold_at_fpr(np.array([1, 1]), np.array([0.1, 0.2]), 0.1)
    with pytest.raises(ValueError):
        threshold_at_fpr(np.array([0, 1]), np.array([0.1, 0.2]), 1.5)


def test_max_f1_matches_brute_force(scored_example) -> None:  # type: ignore[no-untyped-def]
    y, s = scored_example
    t = threshold_max_f1(y, s)
    best = max(f1_score(y, (s >= c).astype(int), zero_division=0) for c in np.unique(s))
    assert f1_score(y, (s >= t).astype(int)) == pytest.approx(best)


@pytest.mark.parametrize("budget", [0, 1, 7, 50, 400, 1000])
def test_budget(scored_example, budget: int) -> None:  # type: ignore[no-untyped-def]
    _, s = scored_example
    t = threshold_for_budget(s, budget)
    assert apply_threshold(s, t).sum() == min(budget, len(s))


def test_budget_with_ties_never_exceeds() -> None:
    s = np.array([0.9, 0.8, 0.8, 0.8, 0.1])
    n = apply_threshold(s, threshold_for_budget(s, 2)).sum()
    assert n == 1


def test_fpr_budget_survives_float_error() -> None:
    # 0.29 * 100 is 28.999999999999996 in floats, but 29 false alerts are allowed
    y = np.array([0] * 100 + [1])
    s = np.append(np.arange(100) / 100, 0.5)
    fpr, _ = _fpr_recall(y, s, threshold_at_fpr(y, s, 0.29))
    assert fpr == pytest.approx(0.29)


def test_max_f1_and_budget_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        threshold_max_f1(np.array([0, 0]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        threshold_for_budget(np.array([0.1]), -1)
    with pytest.raises(ValueError):
        threshold_for_budget(np.array([]), 1)
    with pytest.raises(ValueError):
        counts_at_cutoffs(np.array([0, 1]), np.array([0.1]))
