"""CORE tests for the report logic in amlgraph.explain.report (select_alerts, reason_codes,
build_alert_report). Rendering is plumbing and is tested in test_report_render.py."""

from __future__ import annotations

import numpy as np
import pytest

from amlgraph.explain.attributions import FeatureContribution
from amlgraph.explain.neighbourhood import NeighbourhoodSummary
from amlgraph.explain.report import build_alert_report, reason_codes, select_alerts

pytestmark = pytest.mark.core


def _nb(**kw: int) -> NeighbourhoodSummary:
    base: dict[str, object] = {
        "node": 0,
        "in_degree": 1,
        "out_degree": 1,
        "n_neighbours": 2,
        "n_known_illicit": 0,
        "n_known_licit": 1,
        "n_unknown": 1,
        "n_two_hop": 3,
        "n_two_hop_known_illicit": 0,
        "max_neighbour_score": 0.2,
        "mean_neighbour_score": 0.1,
    }
    base.update(kw)
    return NeighbourhoodSummary(**base)  # type: ignore[arg-type]


FEATS = [
    FeatureContribution("local_3", 2.0, 0.30),
    FeatureContribution("agg_10", -1.0, -0.20),
    FeatureContribution("local_7", 0.5, 0.10),
    FeatureContribution("local_9", 0.5, 0.05),
    FeatureContribution("agg_1", 0.5, 0.01),
]


def test_select_alerts_order_mask_topk() -> None:
    s = np.array([0.9, 0.2, 0.95, 0.9, 0.7, 0.99])
    mask = np.array([True, True, True, True, True, False])
    assert select_alerts(s, 0.5, mask).tolist() == [2, 0, 3, 4]
    assert select_alerts(s, 0.5, mask, top_k=2).tolist() == [2, 0]
    assert select_alerts(s, 0.999, mask).tolist() == []


def test_reason_codes_rules_and_order() -> None:
    codes = reason_codes(0.9, 0.5, FEATS, _nb(n_known_illicit=2, in_degree=12))
    assert codes == [
        "KNOWN_ILLICIT_NEIGHBOUR",
        "HIGH_FAN_IN",
        "FEATURE_local_3",
        "FEATURE_local_7",
        "FEATURE_local_9",
    ]


def test_reason_codes_two_hop_and_borderline() -> None:
    codes = reason_codes(0.52, 0.5, [], _nb(n_two_hop_known_illicit=1, out_degree=10))
    assert codes == ["ILLICIT_WITHIN_2_HOPS", "HIGH_FAN_OUT", "BORDERLINE_SCORE"]


def test_reason_codes_without_neighbourhood() -> None:
    assert reason_codes(0.9, 0.5, FEATS[:1], None) == ["FEATURE_local_3"]


def test_build_alert_report() -> None:
    r = build_alert_report(
        node=4,
        rank=1,
        tx_id=123456,
        time_step=40,
        model_name="rf",
        score=0.91234,
        threshold=0.42,
        top_features=FEATS,
        neighbourhood=_nb(n_known_illicit=1),
    )
    assert r.alert_id == "rf-t40-123456"
    assert "KNOWN_ILLICIT_NEIGHBOUR" in r.reason_codes
    assert "123456" in r.narrative
    assert "0.912" in r.narrative
    assert "0.420" in r.narrative
    assert "local_3" in r.narrative
    assert "is laundering" not in r.narrative.lower()


def test_one_hop_code_replaces_two_hop_code() -> None:
    nb = _nb(n_known_illicit=1, n_two_hop_known_illicit=5)
    assert reason_codes(0.9, 0.5, [], nb) == ["KNOWN_ILLICIT_NEIGHBOUR"]
