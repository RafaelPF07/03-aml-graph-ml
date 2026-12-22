"""PLUMBING tests: raw loader and graph conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amlgraph.data import (
    CLASSES_FILE,
    FEATURES_FILE,
    feature_column_names,
    load_frames,
    load_graph,
    raw_files_present,
    select_feature_columns,
    subgraph,
    to_undirected,
)


def test_feature_column_layout() -> None:
    cols = feature_column_names()
    assert len(cols) == 167  # txId + 166 features (time step is feature 1)
    assert cols[:2] == ["txId", "time_step"]
    assert cols[-1] == "agg_72"
    assert len(select_feature_columns("local")) == 93
    assert len(select_feature_columns("all")) == 165
    assert "time_step" not in select_feature_columns("all")


def test_select_feature_columns_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        select_feature_columns("everything")  # type: ignore[arg-type]


def test_load_frames_maps_labels(raw_dir: Path) -> None:
    frames = load_frames(raw_dir)
    raw = pd.read_csv(raw_dir / CLASSES_FILE, dtype=str)
    merged = raw.assign(txId=raw["txId"].astype("int64")).merge(frames.classes, on="txId")
    assert (merged.loc[merged["class"] == "1", "label"] == 1).all()
    assert (merged.loc[merged["class"] == "2", "label"] == 0).all()
    assert (merged.loc[merged["class"] == "unknown", "label"] == -1).all()


def test_load_graph_shapes_and_order(raw_dir: Path) -> None:
    g = load_graph(raw_dir, feature_set="all")
    assert g.x.shape == (100, 165)
    assert g.x.dtype == np.float32
    assert g.edge_index.shape[0] == 2
    assert g.edge_index.max() < g.num_nodes
    assert np.all(np.diff(g.time_step) >= 0), "nodes sorted by time step"
    # edges stay inside one time step, as in Elliptic
    assert np.all(g.time_step[g.edge_index[0]] == g.time_step[g.edge_index[1]])


def test_load_graph_local_features(raw_dir: Path) -> None:
    g = load_graph(raw_dir, feature_set="local")
    assert g.x.shape[1] == 93


def test_feature_values_follow_their_tx(raw_dir: Path) -> None:
    raw = pd.read_csv(raw_dir / FEATURES_FILE, header=None)
    g = load_graph(raw_dir)
    tx = int(raw.iloc[3, 0])
    node = int(np.flatnonzero(g.tx_id == tx)[0])
    np.testing.assert_allclose(g.x[node], raw.iloc[3, 2:].to_numpy(dtype=np.float32))


def test_missing_files_error_message(tmp_path: Path) -> None:
    assert not raw_files_present(tmp_path)
    with pytest.raises(FileNotFoundError, match="amlgraph download"):
        load_frames(tmp_path)


def test_summary_by_step(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    s = tiny_graph.summary_by_step()
    assert list(s["time_step"]) == list(range(1, 11))
    assert int(s[["illicit", "licit", "unknown"]].sum().sum()) == tiny_graph.num_nodes
    assert s["illicit_rate"].between(0, 1).all()


def test_to_undirected_symmetric_and_deduped(path_graph_edges: np.ndarray) -> None:
    directed = np.array([[0, 1, 2, 0], [1, 2, 3, 1]])
    und = to_undirected(directed)
    pairs = set(map(tuple, und.T.tolist()))
    assert pairs == set(map(tuple, path_graph_edges.T.tolist()))
    assert und.shape[1] == len(pairs)


def test_node_frame_columns(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    df = tiny_graph.node_frame()
    assert list(df.columns[:3]) == ["txId", "time_step", "label"]
    assert len(df) == tiny_graph.num_nodes


def test_subgraph_renumbers_nodes_and_drops_crossing_edges() -> None:
    ei = np.array([[0, 1, 3, 4], [1, 3, 4, 0]])
    nodes, sub = subgraph(ei, np.array([True, False, False, True, True]))
    assert nodes.tolist() == [0, 3, 4]
    assert sub.tolist() == [[1, 2], [2, 0]]  # 3->4 and 4->0
