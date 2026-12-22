"""CORE tests for amlgraph.metrics. sklearn is the reference implementation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from amlgraph.metrics import alert_volume_by_step, evaluate, illicit_prf, pr_auc, recall_at_fpr

pytestmark = pytest.mark.core


def test_prf_matches_sklearn(scored_example) -> None:  # type: ignore[no-untyped-def]
    y, s = scored_example
    pred = (s > 0.6).astype(int)
    out = illicit_prf(y, pred)
    assert out["precision"] == pytest.approx(precision_score(y, pred))
    assert out["recall"] == pytest.approx(recall_score(y, pred))
    assert out["f1"] == pytest.approx(f1_score(y, pred))


def test_prf_zero_division() -> None:
    out = illicit_prf(np.array([0, 0, 1]), np.array([0, 0, 0]))
    assert out == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_pr_auc_matches_sklearn(scored_example) -> None:  # type: ignore[no-untyped-def]
    y, s = scored_example
    assert pr_auc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-9)


def test_pr_auc_with_ties() -> None:
    y = np.array([1, 0, 1, 0, 0, 1, 0])
    s = np.array([0.8, 0.8, 0.5, 0.5, 0.5, 0.2, 0.1])
    assert pr_auc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-9)


def test_pr_auc_perfect() -> None:
    y = np.array([0, 0, 0, 1, 1])
    assert pr_auc(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == pytest.approx(1.0)


def test_recall_at_fpr_perfect_separation() -> None:
    y = np.array([0] * 100 + [1] * 10)
    s = np.concatenate([np.linspace(0, 0.4, 100), np.linspace(0.6, 1, 10)])
    assert recall_at_fpr(y, s, 0.01) == pytest.approx(1.0)


def test_alert_volume_by_step() -> None:
    t = np.array([35, 35, 35, 36, 36, 37])
    y = np.array([1, 0, 0, 1, 1, 0])
    p = np.array([1, 1, 0, 0, 1, 0])
    df = alert_volume_by_step(t, y, p)
    assert list(df.columns[:6]) == [
        "time_step",
        "n_labelled",
        "n_illicit",
        "n_alerts",
        "n_true_alerts",
        "precision",
    ]
    assert df["time_step"].tolist() == [35, 36, 37]
    assert df["n_alerts"].tolist() == [2, 1, 0]
    assert df["n_true_alerts"].tolist() == [1, 1, 0]
    assert df.loc[0, "precision"] == pytest.approx(0.5)
    assert df.loc[1, "recall"] == pytest.approx(0.5)
    assert df.loc[2, "f1"] == 0.0


def test_evaluate_summary_keys_and_shutdown_split(elliptic_like_graph) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    m = (g.y >= 0) & (g.time_step >= 35)
    rng = np.random.default_rng(0)
    s = np.clip(0.3 * g.y[m] + rng.random(int(m.sum())) * 0.7, 0, 1)
    res = evaluate(g.y[m], s, g.time_step[m], threshold=0.5, max_fpr=0.05, shutdown_step=43)
    for k in [
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "recall_at_fpr",
        "fpr",
        "alerts_total",
        "alerts_per_step_mean",
        "f1_pre_shutdown",
        "f1_post_shutdown",
    ]:
        assert k in res.summary, k
    assert isinstance(res.per_step, pd.DataFrame)
    assert len(res.per_step) == 15
    assert res.summary["alerts_total"] == int((s >= 0.5).sum())
    pre = g.time_step[m] < 43
    exp_pre = f1_score(g.y[m][pre], (s[pre] >= 0.5).astype(int), zero_division=0)
    assert res.summary["f1_pre_shutdown"] == pytest.approx(exp_pre)
    assert res.threshold == 0.5


def test_pr_auc_matches_sklearn_on_random_ties() -> None:
    rng = np.random.default_rng(3)
    for _ in range(50):
        y = (rng.random(80) < 0.2).astype(int)
        y[0] = 1
        s = rng.integers(0, 6, size=80) / 5
        assert pr_auc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-9)


def test_pr_auc_degenerate_inputs() -> None:
    assert pr_auc(np.array([0, 0]), np.array([0.1, 0.2])) == 0.0
    assert pr_auc(np.array([], dtype=int), np.array([])) == 0.0


def test_evaluate_rejects_unknown_labels_and_handles_one_sided_data() -> None:
    y, s, t = np.array([1, 0, 0]), np.array([0.9, 0.1, 0.8]), np.array([35, 35, 36])
    with pytest.raises(ValueError, match="labelled"):
        evaluate(np.array([1, 0, -1]), s, t, threshold=0.5)
    res = evaluate(y, s, t, threshold=0.5)
    assert res.summary["f1_pre_shutdown"] == pytest.approx(2 / 3)
    assert np.isnan(res.summary["f1_post_shutdown"])
