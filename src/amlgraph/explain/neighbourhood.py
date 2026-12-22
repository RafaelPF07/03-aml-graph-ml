"""PLUMBING: describe a flagged node's transaction neighbourhood.

An analyst reviewing an alert asks: where did the money come from, where did it go, and do
any of those counterparties have a known label? This module answers with counts only.

Label caution: ``known_labels`` should hold only labels an investigator would have at decision
time (training-period labels). Passing test labels here leaks the answer into the report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from amlgraph import ILLICIT, LICIT, UNKNOWN


@dataclass
class NeighbourhoodSummary:
    node: int
    in_degree: int  # transactions paying into this one
    out_degree: int  # transactions this one pays into
    n_neighbours: int  # distinct 1-hop neighbours (either direction)
    n_known_illicit: int
    n_known_licit: int
    n_unknown: int
    n_two_hop: int  # distinct nodes exactly 2 hops away (undirected)
    n_two_hop_known_illicit: int
    max_neighbour_score: float | None
    mean_neighbour_score: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _neighbours(node: int, src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = src[dst == node]
    succs = dst[src == node]
    return preds, succs


def neighbourhood_summary(
    node: int,
    edge_index: np.ndarray,
    known_labels: np.ndarray,
    scores: np.ndarray | None = None,
) -> NeighbourhoodSummary:
    """Summarise 1-hop and 2-hop neighbourhood of ``node`` on the DIRECTED edge list."""
    src, dst = edge_index[0], edge_index[1]
    preds, succs = _neighbours(node, src, dst)
    one_hop = np.setdiff1d(np.union1d(preds, succs), [node])
    two_hop_set: set[int] = set()
    for nb in one_hop:
        p, s = _neighbours(int(nb), src, dst)
        two_hop_set.update(int(v) for v in np.concatenate([p, s]))
    two_hop = np.array(sorted(two_hop_set - set(one_hop.tolist()) - {node}), dtype=np.int64)
    lab = known_labels[one_hop] if one_hop.size else np.array([], dtype=np.int64)
    max_s = mean_s = None
    if scores is not None and one_hop.size:
        max_s = float(np.max(scores[one_hop]))
        mean_s = float(np.mean(scores[one_hop]))
    return NeighbourhoodSummary(
        node=int(node),
        in_degree=int(preds.size),
        out_degree=int(succs.size),
        n_neighbours=int(one_hop.size),
        n_known_illicit=int(np.sum(lab == ILLICIT)),
        n_known_licit=int(np.sum(lab == LICIT)),
        n_unknown=int(np.sum(lab == UNKNOWN)),
        n_two_hop=int(two_hop.size),
        n_two_hop_known_illicit=int(np.sum(known_labels[two_hop] == ILLICIT))
        if two_hop.size
        else 0,
        max_neighbour_score=max_s,
        mean_neighbour_score=mean_s,
    )


def labels_known_at(y: np.ndarray, time_step: np.ndarray, last_known_step: int) -> np.ndarray:
    """Copy of ``y`` with labels after ``last_known_step`` hidden (set to -1)."""
    out = y.copy()
    out[time_step > last_known_step] = UNKNOWN
    return out
