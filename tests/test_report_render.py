"""PLUMBING tests: Markdown rendering and report files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph.explain.attributions import FeatureContribution, top_k_features
from amlgraph.explain.neighbourhood import NeighbourhoodSummary
from amlgraph.explain.report import (
    ATTRIBUTION_NOTE,
    DISCLAIMER,
    MASK_NOTE,
    AlertReport,
    render_markdown,
    write_reports,
)


def _report(rank: int = 1) -> AlertReport:
    nb = NeighbourhoodSummary(0, 2, 1, 3, 1, 1, 1, 4, 0, 0.8, 0.5)
    return AlertReport(
        alert_id=f"rf-t40-{100 + rank}",
        rank=rank,
        node=0,
        tx_id=100 + rank,
        time_step=40,
        model_name="rf",
        score=0.9,
        threshold=0.4,
        top_features=[FeatureContribution("local_1", 1.5, 0.2)],
        neighbourhood=nb,
        reason_codes=["KNOWN_ILLICIT_NEIGHBOUR"],
        narrative="Flagged for review.",
    )


def test_render_contains_key_fields() -> None:
    md = render_markdown(_report())
    assert "# Alert rf-t40-101" in md
    assert "| local_1 |" in md
    assert "Known illicit neighbours: 1" in md
    assert DISCLAIMER in md


def test_attribution_note_depends_on_the_explainer() -> None:
    report = _report()
    assert ATTRIBUTION_NOTE in render_markdown(report)
    report.model_name = "sage"
    assert MASK_NOTE in render_markdown(report)


def test_write_reports(tmp_path: Path) -> None:
    idx = write_reports([_report(1), _report(2)], tmp_path / "alerts")
    df = pd.read_csv(idx)
    assert df["rank"].tolist() == [1, 2]
    assert all((tmp_path / "alerts" / f).exists() for f in df["file"])


def test_top_k_features_by_abs() -> None:
    out = top_k_features(
        np.array([0.1, -0.5, 0.3]), np.array([1.0, 2.0, 3.0]), ["a", "b", "c"], k=2
    )
    assert [f.name for f in out] == ["b", "c"]
    assert out[0].value == 2.0
    assert out[0].attribution == -0.5
