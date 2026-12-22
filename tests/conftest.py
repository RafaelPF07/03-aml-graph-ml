"""Shared fixtures. Everything is synthetic and tiny: no downloads in tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amlgraph.data import EllipticGraph
from amlgraph.synthetic import make_synthetic_graph, write_synthetic_raw


@pytest.fixture
def tiny_graph() -> EllipticGraph:
    """10 time steps x 60 nodes, 8 features, ~10% illicit, half the labels hidden."""
    return make_synthetic_graph(n_steps=10, nodes_per_step=60, n_features=8, seed=0)


@pytest.fixture
def elliptic_like_graph() -> EllipticGraph:
    """49 time steps (like Elliptic) x 30 nodes, with a feature shift at step 43."""
    return make_synthetic_graph(n_steps=49, nodes_per_step=30, n_features=8, shift_step=43, seed=1)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """Directory containing the 3 CSVs in exact raw Elliptic format (synthetic content)."""
    return write_synthetic_raw(tmp_path / "raw", seed=0, n_steps=4, nodes_per_step=25)


@pytest.fixture
def path_graph_edges() -> np.ndarray:
    """Undirected path 0-1-2-3 as a (2, 6) edge_index with both directions."""
    return np.array([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=np.int64)


@pytest.fixture
def scored_example() -> tuple[np.ndarray, np.ndarray]:
    """Random labels/scores with signal: 400 nodes, ~15% positive."""
    rng = np.random.default_rng(7)
    y = (rng.random(400) < 0.15).astype(np.int64)
    s = rng.normal(size=400) + 1.5 * y
    return y, 1 / (1 + np.exp(-s))
