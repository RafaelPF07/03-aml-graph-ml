"""CORE tests for amlgraph.splits."""

from __future__ import annotations

import numpy as np
import pytest

from amlgraph.splits import expanding_window_splits, step_mask, temporal_split

pytestmark = pytest.mark.core


def test_step_mask_inclusive() -> None:
    t = np.array([1, 2, 3, 4, 5])
    assert step_mask(t, (2, 4)).tolist() == [False, True, True, True, False]


def test_default_split_properties(elliptic_like_graph) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    s = temporal_split(g.time_step, g.y)
    # disjoint
    assert not (s.train & s.val).any()
    assert not (s.val & s.test).any()
    assert not (s.train & s.test).any()
    # labelled only
    for m in (s.train, s.val, s.test):
        assert (g.y[m] >= 0).all()
    # ordered in time
    assert g.time_step[s.train].max() < g.time_step[s.val].min()
    assert g.time_step[s.val].max() < g.time_step[s.test].min()
    assert g.time_step[s.test].min() == 35
    assert g.time_step[s.test].max() == 49
    # every labelled node lands in exactly one split
    assert int(s.train.sum() + s.val.sum() + s.test.sum()) == int((g.y >= 0).sum())
    assert s.train_steps == (1, 30)


def test_labelled_only_false_keeps_unknowns(elliptic_like_graph) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    s = temporal_split(g.time_step, g.y, labelled_only=False)
    assert (g.y[s.train] == -1).any()
    assert int(s.test.sum()) == int(((g.time_step >= 35) & (g.time_step <= 49)).sum())


@pytest.mark.parametrize(
    ("train", "val", "test"),
    [((1, 30), (30, 34), (35, 49)), ((1, 30), (31, 36), (35, 49)), ((5, 10), (1, 4), (35, 49))],
)
def test_overlapping_or_unordered_ranges_raise(elliptic_like_graph, train, val, test) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    with pytest.raises(ValueError):
        temporal_split(g.time_step, g.y, train, val, test)


def test_empty_split_raises() -> None:
    t = np.array([1, 1, 2, 2])
    y = np.array([1, 0, 1, 0])
    with pytest.raises(ValueError):
        temporal_split(t, y, (1, 1), (2, 2), (3, 3))


def test_no_positive_in_train_raises() -> None:
    t = np.array([1, 1, 2, 2, 3, 3])
    y = np.array([0, 0, 1, 0, 1, 0])
    with pytest.raises(ValueError):
        temporal_split(t, y, (1, 1), (2, 2), (3, 3))


def test_expanding_window(elliptic_like_graph) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    folds = expanding_window_splits(
        g.time_step, g.y, first_train_end=20, val_len=4, test_len=5, stride=5
    )
    assert [f.test_steps for f in folds] == [(25, 29), (30, 34), (35, 39), (40, 44), (45, 49)]
    assert all(f.train_steps[0] == 1 for f in folds)
    assert folds[0].val_steps == (21, 24)


def test_reversed_range_raises(elliptic_like_graph) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    with pytest.raises(ValueError, match="reversed"):
        temporal_split(g.time_step, g.y, (30, 1), (31, 34), (35, 49))


def test_expanding_window_folds_never_look_ahead(elliptic_like_graph) -> None:  # type: ignore[no-untyped-def]
    g = elliptic_like_graph
    for f in expanding_window_splits(g.time_step, g.y):
        assert g.time_step[f.train].max() < g.time_step[f.val].min()
        assert g.time_step[f.val].max() < g.time_step[f.test].min()
    with pytest.raises(ValueError):
        expanding_window_splits(g.time_step, g.y, stride=0)
