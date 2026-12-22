"""Per-alert explanation reports.

CORE (Rafael writes): ``select_alerts``, ``reason_codes``, ``build_alert_report``.
PLUMBING (done):      ``AlertReport``, ``render_markdown``, ``write_reports``.

The report is what a compliance analyst reads before deciding whether to escalate (in the UK,
a nominated officer decides whether to file a Suspicious Activity Report with the NCA). It
must say why the model flagged the transaction in terms the analyst can check, and it must
not overstate certainty: a score is a ranking signal, not a finding of guilt.

Reason codes (fixed vocabulary so reports can be aggregated and audited):

    KNOWN_ILLICIT_NEIGHBOUR   >= 1 direct neighbour has a known illicit label
    ILLICIT_WITHIN_2_HOPS     no direct illicit neighbour but >= 1 known illicit node at 2 hops
    HIGH_FAN_IN               in_degree  >= fan_threshold
    HIGH_FAN_OUT              out_degree >= fan_threshold
    FEATURE_<name>            one per top feature with attribution > 0, at most 3, in the
                              order given (largest |attribution| first)
    BORDERLINE_SCORE          score - threshold < borderline_margin

Order in the output list: neighbour codes, fan codes, feature codes, BORDERLINE_SCORE last.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from amlgraph.explain.attributions import FeatureContribution
from amlgraph.explain.neighbourhood import NeighbourhoodSummary

DISCLAIMER = (
    "Model output for analyst triage only. A high score ranks this transaction for review; "
    "it is not evidence of wrongdoing. Research prototype on public, anonymised data."
)


@dataclass
class AlertReport:
    alert_id: str
    rank: int  # 1 = highest score among alerts in this batch
    node: int
    tx_id: int
    time_step: int
    model_name: str
    score: float
    threshold: float
    top_features: list[FeatureContribution]
    neighbourhood: NeighbourhoodSummary | None
    reason_codes: list[str]
    narrative: str
    extra: dict[str, float] = field(default_factory=dict)


def select_alerts(
    scores: np.ndarray, threshold: float, candidate_mask: np.ndarray, top_k: int | None = None
) -> np.ndarray:
    """Node indices to report on: candidates with ``score >= threshold``, sorted by score
    descending (ties broken by lower node index first), truncated to ``top_k`` if given.

    ``candidate_mask`` is usually the test-period mask INCLUDING unknown nodes: in production
    every transaction is scored, labelled or not.
    """
    raise NotImplementedError("Rafael: filter by mask and threshold, stable sort by -score, slice")


def reason_codes(
    score: float,
    threshold: float,
    top_features: list[FeatureContribution],
    neighbourhood: NeighbourhoodSummary | None,
    fan_threshold: int = 10,
    borderline_margin: float = 0.05,
) -> list[str]:
    """Apply the reason-code rules in the module docstring. Pure function, no I/O."""
    raise NotImplementedError("Rafael: implement the rules table in the module docstring")


def build_alert_report(
    node: int,
    rank: int,
    tx_id: int,
    time_step: int,
    model_name: str,
    score: float,
    threshold: float,
    top_features: list[FeatureContribution],
    neighbourhood: NeighbourhoodSummary | None,
) -> AlertReport:
    """Assemble one report.

    - ``alert_id`` = f"{model_name}-t{time_step}-{tx_id}"
    - ``reason_codes`` from ``reason_codes(...)`` with default parameters
    - ``narrative``: 2-4 plain sentences an analyst can verify. Must include the tx id, the
      score to 3 decimals and the threshold to 3 decimals, and mention the strongest feature
      when ``top_features`` is non-empty. No certainty language ("is laundering"); use
      "flagged", "ranked", "consistent with".
    """
    raise NotImplementedError("Rafael: build alert_id, codes and narrative, return AlertReport")


def render_markdown(r: AlertReport) -> str:
    """PLUMBING: one alert as Markdown."""
    lines = [
        f"# Alert {r.alert_id}",
        "",
        f"- Rank: {r.rank}",
        f"- Transaction id: {r.tx_id} (node {r.node}), time step {r.time_step}",
        f"- Model: {r.model_name}",
        f"- Score: {r.score:.3f} (threshold {r.threshold:.3f})",
        f"- Reason codes: {', '.join(r.reason_codes) if r.reason_codes else 'none'}",
        "",
        "## Summary",
        "",
        r.narrative,
        "",
        "## Top features",
        "",
        "| Feature | Value | Attribution |",
        "|---|---:|---:|",
    ]
    lines += [f"| {f.name} | {f.value:.4g} | {f.attribution:+.4f} |" for f in r.top_features]
    if r.neighbourhood is not None:
        n = r.neighbourhood
        lines += [
            "",
            "## Neighbourhood",
            "",
            f"- In-degree {n.in_degree}, out-degree {n.out_degree}, distinct neighbours {n.n_neighbours}",
            f"- Known illicit neighbours: {n.n_known_illicit}; known licit: {n.n_known_licit}; "
            f"unknown: {n.n_unknown}",
            f"- Two-hop nodes: {n.n_two_hop} (known illicit: {n.n_two_hop_known_illicit})",
        ]
        if n.max_neighbour_score is not None:
            lines.append(
                f"- Neighbour scores: max {n.max_neighbour_score:.3f}, mean {n.mean_neighbour_score:.3f}"
            )
    lines += ["", "---", "", f"_{DISCLAIMER}_", ""]
    return "\n".join(lines)


def write_reports(reports: list[AlertReport], out_dir: str | Path) -> Path:
    """PLUMBING: write one Markdown file per alert plus ``index.csv``. Returns the index path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.csv"
    with open(index, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "alert_id", "tx_id", "time_step", "score", "reason_codes", "file"])
        for r in reports:
            name = f"{r.rank:03d}_{r.alert_id}.md"
            (out / name).write_text(render_markdown(r), encoding="utf-8")
            w.writerow(
                [
                    r.rank,
                    r.alert_id,
                    r.tx_id,
                    r.time_step,
                    f"{r.score:.6f}",
                    ";".join(r.reason_codes),
                    name,
                ]
            )
    return index
