"""PLUMBING tests: synthetic generator keeps the properties the rest of the code relies on."""

from __future__ import annotations

import numpy as np

from amlgraph.synthetic import make_synthetic_graph


def test_deterministic() -> None:
    a = make_synthetic_graph(seed=3)
    b = make_synthetic_graph(seed=3)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.edge_index, b.edge_index)


def test_every_step_has_both_classes(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    for t in np.unique(tiny_graph.time_step):
        yt = tiny_graph.y[tiny_graph.time_step == t]
        assert (yt == 1).any() and (yt == 0).any()


def test_no_cross_step_edges_or_self_loops(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    s, d = tiny_graph.edge_index
    assert np.all(tiny_graph.time_step[s] == tiny_graph.time_step[d])
    assert np.all(s != d)


def test_illicit_features_shifted(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    g = tiny_graph
    assert g.x[g.y == 1].mean() > g.x[g.y == 0].mean() + 0.5
