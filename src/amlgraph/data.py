"""PLUMBING: download and load the Elliptic Bitcoin dataset into NumPy arrays and DataFrames.

Raw files (identical content on Kaggle "ellipticco/elliptic-data-set" and on the PyG mirror):

- ``elliptic_txs_features.csv``  no header. col 0 = txId, col 1 = time step (1..49),
  cols 2..94 = 93 more local features, cols 95..166 = 72 aggregated features.
  The "166 features" in the paper count the time step as feature 1.
- ``elliptic_txs_edgelist.csv``  header ``txId1,txId2`` (directed: money flows txId1 -> txId2).
- ``elliptic_txs_classes.csv``   header ``txId,class`` with class in {"1", "2", "unknown"}.
  "1" = illicit, "2" = licit.

Label convention in this package: 1 = illicit, 0 = licit, -1 = unknown.
(PyG's ``EllipticBitcoinDataset`` uses 2 for unknown. Do not mix the two.)

The time step is never part of the model feature matrix ``x``; it is kept separately in
``EllipticGraph.time_step``. With a temporal split every test time step is outside the
training range, so a model that uses it as a feature extrapolates on it.
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from amlgraph import ILLICIT, LICIT, UNKNOWN

log = logging.getLogger(__name__)

PYG_BASE_URL = "https://data.pyg.org/datasets/elliptic"
KAGGLE_DATASET = "ellipticco/elliptic-data-set"
FEATURES_FILE = "elliptic_txs_features.csv"
EDGES_FILE = "elliptic_txs_edgelist.csv"
CLASSES_FILE = "elliptic_txs_classes.csv"
RAW_FILES = (FEATURES_FILE, EDGES_FILE, CLASSES_FILE)

N_LOCAL_EXTRA = 93  # local features after the time step
N_AGG = 72
LABEL_MAP = {"1": ILLICIT, "2": LICIT, "unknown": UNKNOWN}

FeatureSet = Literal["local", "all"]


def feature_column_names() -> list[str]:
    """Column names for the raw features CSV (167 columns)."""
    local = [f"local_{i}" for i in range(1, N_LOCAL_EXTRA + 1)]
    agg = [f"agg_{i}" for i in range(1, N_AGG + 1)]
    return ["txId", "time_step", *local, *agg]


def download_elliptic(
    raw_dir: str | Path, force: bool = False, timeout: float = 120.0
) -> list[Path]:
    """Download the three raw CSVs from the PyG mirror into ``raw_dir``.

    Uses the same URLs as ``torch_geometric.datasets.EllipticBitcoinDataset`` so torch is not
    needed. Respects HTTPS_PROXY via urllib. Returns the CSV paths.
    """
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for name in RAW_FILES:
        csv_path = raw / name
        if csv_path.exists() and not force:
            log.info("exists, skipping: %s", csv_path)
            out.append(csv_path)
            continue
        url = f"{PYG_BASE_URL}/{name}.zip"
        zip_path = raw / f"{name}.zip"
        log.info("downloading %s", url)
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(zip_path, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.namelist() if m.endswith(name)]
            if not members:
                raise RuntimeError(f"{name} not found inside {zip_path}")
            with zf.open(members[0]) as src, open(csv_path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        zip_path.unlink()
        out.append(csv_path)
    return out


def raw_files_present(raw_dir: str | Path) -> bool:
    raw = Path(raw_dir)
    return all((raw / f).exists() for f in RAW_FILES)


@dataclass
class EllipticFrames:
    """The three raw tables as DataFrames."""

    features: pd.DataFrame  # txId, time_step, local_1..local_93, agg_1..agg_72
    edges: pd.DataFrame  # txId1, txId2
    classes: pd.DataFrame  # txId, label (int: 1 / 0 / -1)


def load_frames(raw_dir: str | Path) -> EllipticFrames:
    """Read the raw CSVs. Raises FileNotFoundError with a hint if they are missing."""
    raw = Path(raw_dir)
    missing = [f for f in RAW_FILES if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {raw}. Run `uv run amlgraph download` "
            f"or download Kaggle dataset {KAGGLE_DATASET} and unzip into {raw}."
        )
    # float32 features halve the peak memory (the CSV is ~700 MB of text)
    dtypes = {i: "int64" if i < 2 else "float32" for i in range(len(feature_column_names()))}
    features = pd.read_csv(raw / FEATURES_FILE, header=None, dtype=dtypes)
    if features.shape[1] != len(feature_column_names()):
        raise ValueError(
            f"Expected {len(feature_column_names())} feature columns, got {features.shape[1]}"
        )
    features.columns = feature_column_names()
    edges = pd.read_csv(raw / EDGES_FILE).astype("int64")
    edges.columns = ["txId1", "txId2"]
    classes = pd.read_csv(raw / CLASSES_FILE, dtype={"txId": "int64", "class": "string"})
    unknown_values = set(classes["class"].unique()) - set(LABEL_MAP)
    if unknown_values:
        raise ValueError(f"Unexpected class values: {unknown_values}")
    classes = pd.DataFrame(
        {"txId": classes["txId"], "label": classes["class"].map(LABEL_MAP).astype("int64")}
    )
    return EllipticFrames(features=features, edges=edges, classes=classes)


@dataclass
class EllipticGraph:
    """Whole graph in array form. Node ``i`` is row ``i`` everywhere."""

    x: np.ndarray  # (N, F) float32
    y: np.ndarray  # (N,) int64 in {1, 0, -1}
    time_step: np.ndarray  # (N,) int64 in 1..49
    tx_id: np.ndarray  # (N,) int64 original transaction id
    edge_index: np.ndarray  # (2, E) int64 node indices, directed src -> dst
    feature_names: list[str] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def labelled_mask(self) -> np.ndarray:
        return self.y != UNKNOWN

    def summary_by_step(self) -> pd.DataFrame:
        """Counts of illicit / licit / unknown nodes per time step."""
        df = pd.DataFrame({"time_step": self.time_step, "y": self.y})
        out = (
            df.assign(
                illicit=df["y"].eq(ILLICIT),
                licit=df["y"].eq(LICIT),
                unknown=df["y"].eq(UNKNOWN),
            )
            .groupby("time_step")[["illicit", "licit", "unknown"]]
            .sum()
            .astype("int64")
        )
        out["illicit_rate"] = out["illicit"] / (out["illicit"] + out["licit"]).clip(lower=1)
        return out.reset_index()

    def node_frame(self) -> pd.DataFrame:
        """Features plus metadata as one DataFrame (handy for tabular models and SHAP)."""
        df = pd.DataFrame(self.x, columns=self.feature_names)
        df.insert(0, "label", self.y)
        df.insert(0, "time_step", self.time_step)
        df.insert(0, "txId", self.tx_id)
        return df


def select_feature_columns(feature_set: FeatureSet) -> list[str]:
    """Model feature columns. Excludes txId and time_step on purpose (see module docstring)."""
    local = [f"local_{i}" for i in range(1, N_LOCAL_EXTRA + 1)]
    if feature_set == "local":
        return local
    if feature_set == "all":
        return [*local, *[f"agg_{i}" for i in range(1, N_AGG + 1)]]
    raise ValueError(f"unknown feature_set {feature_set!r}")


def frames_to_graph(frames: EllipticFrames, feature_set: FeatureSet = "all") -> EllipticGraph:
    feats = frames.features.merge(frames.classes, on="txId", how="left", validate="one_to_one")
    if feats["label"].isna().any():
        raise ValueError("Some transactions have no row in the classes file")
    feats = feats.sort_values(["time_step", "txId"]).reset_index(drop=True)
    index_of = pd.Series(np.arange(len(feats), dtype=np.int64), index=feats["txId"].to_numpy())
    src = index_of.reindex(frames.edges["txId1"].to_numpy())
    dst = index_of.reindex(frames.edges["txId2"].to_numpy())
    if src.isna().any() or dst.isna().any():
        raise ValueError("Edge list references transactions missing from the features file")
    cols = select_feature_columns(feature_set)
    return EllipticGraph(
        x=feats[cols].to_numpy(dtype=np.float32),
        y=feats["label"].to_numpy(dtype=np.int64),
        time_step=feats["time_step"].to_numpy(dtype=np.int64),
        tx_id=feats["txId"].to_numpy(dtype=np.int64),
        edge_index=np.vstack([src.to_numpy(np.int64), dst.to_numpy(np.int64)]),
        feature_names=cols,
    )


def load_graph(raw_dir: str | Path, feature_set: FeatureSet = "all") -> EllipticGraph:
    return frames_to_graph(load_frames(raw_dir), feature_set=feature_set)


def subgraph(edge_index: np.ndarray, node_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nodes in ``node_mask`` and the edges among them, renumbered 0..n-1.

    Returns ``(nodes, edge_index)`` where new node ``i`` is old node ``nodes[i]``. Elliptic has no
    edges between time steps, so a subgraph of whole time steps loses no edges and a GNN gives
    the same output on it as on the full graph.
    """
    nodes = np.flatnonzero(node_mask)
    new_id = np.full(node_mask.shape[0], -1, dtype=np.int64)
    new_id[nodes] = np.arange(nodes.size)
    keep = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    return nodes, new_id[edge_index[:, keep]]


def to_undirected(edge_index: np.ndarray) -> np.ndarray:
    """Add reverse edges and drop duplicates. GCN's symmetric normalisation assumes this."""
    both = np.hstack([edge_index, edge_index[::-1]])
    both = np.unique(both, axis=1)
    return both.astype(np.int64)


def to_pyg_data(graph: EllipticGraph, undirected: bool = True):  # type: ignore[no-untyped-def]
    """Convert to a ``torch_geometric.data.Data``. Requires the ``graph`` extra.

    ``data.y`` keeps -1 for unknown. Masks are attached by the caller from a TemporalSplit.
    """
    import torch
    from torch_geometric.data import Data

    ei = to_undirected(graph.edge_index) if undirected else graph.edge_index
    return Data(
        x=torch.from_numpy(graph.x),
        edge_index=torch.from_numpy(ei),
        y=torch.from_numpy(graph.y),
        time_step=torch.from_numpy(graph.time_step),
        num_nodes=graph.num_nodes,
    )
