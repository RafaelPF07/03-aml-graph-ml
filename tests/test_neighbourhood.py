"""PLUMBING tests: neighbourhood summaries."""

from __future__ import annotations

import numpy as np

from amlgraph.explain.neighbourhood import labels_known_at, neighbourhood_summary


def test_star_and_chain() -> None:
    # 0 -> 1, 2 -> 1, 1 -> 3, 3 -> 4
    ei = np.array([[0, 2, 1, 3], [1, 1, 3, 4]])
    labels = np.array([1, -1, 0, -1, 1])
    scores = np.array([0.9, 0.8, 0.1, 0.5, 0.7])
    s = neighbourhood_summary(1, ei, labels, scores)
    assert (s.in_degree, s.out_degree, s.n_neighbours) == (2, 1, 3)
    assert (s.n_known_illicit, s.n_known_licit, s.n_unknown) == (1, 1, 1)
    assert s.n_two_hop == 1 and s.n_two_hop_known_illicit == 1  # node 4 via 3
    assert s.max_neighbour_score == 0.9
    assert abs(s.mean_neighbour_score - 0.5) < 1e-12


def test_isolated_node() -> None:
    ei = np.array([[0], [1]])
    s = neighbourhood_summary(2, ei, np.array([0, 0, 1]))
    assert s.n_neighbours == 0 and s.max_neighbour_score is None


def test_labels_known_at_hides_future() -> None:
    y = np.array([1, 0, 1, 0])
    t = np.array([1, 2, 3, 4])
    out = labels_known_at(y, t, 2)
    assert out.tolist() == [1, 0, -1, -1]
    assert y.tolist() == [1, 0, 1, 0], "input not mutated"
