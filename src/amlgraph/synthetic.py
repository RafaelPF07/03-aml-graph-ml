"""PLUMBING: tiny synthetic graphs shaped like Elliptic, for tests and smoke runs.

Properties copied from the real data so code paths match:
- nodes belong to time steps 1..T, edges only connect nodes within the same time step;
- labels are 1 (illicit), 0 (licit), -1 (unknown), with illicit rare;
- illicit nodes have shifted features and are more likely to link to other illicit nodes,
  so both a tabular model and a GNN can beat chance;
- optional ``shift_step``: from that step on, the illicit feature shift changes sign on half the
  features, which imitates the post-shutdown degradation seen in the real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph import ILLICIT, LICIT, UNKNOWN
from amlgraph.data import (
    CLASSES_FILE,
    EDGES_FILE,
    FEATURES_FILE,
    EllipticGraph,
    feature_column_names,
    select_feature_columns,
)


def make_synthetic_graph(
    n_steps: int = 10,
    nodes_per_step: int = 60,
    n_features: int = 8,
    illicit_rate: float = 0.1,
    unknown_rate: float = 0.5,
    edges_per_node: float = 1.5,
    signal: float = 1.5,
    shift_step: int | None = None,
    seed: int = 0,
) -> EllipticGraph:
    rng = np.random.default_rng(seed)
    n = n_steps * nodes_per_step
    time_step = np.repeat(np.arange(1, n_steps + 1, dtype=np.int64), nodes_per_step)
    is_illicit = rng.random(n) < illicit_rate
    # guarantee at least one illicit and one licit node per step so per-step metrics are defined
    for t in range(n_steps):
        sl = slice(t * nodes_per_step, (t + 1) * nodes_per_step)
        block = is_illicit[sl]
        block[0] = True
        block[1] = False
        is_illicit[sl] = block

    x = rng.normal(size=(n, n_features)).astype(np.float32)
    direction = np.ones(n_features, dtype=np.float32)
    x[is_illicit] += signal * direction
    if shift_step is not None:
        late = is_illicit & (time_step >= shift_step)
        flip = np.zeros(n_features, dtype=np.float32)
        flip[: n_features // 2] = -2.0 * signal
        x[late] += flip

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    for t in range(n_steps):
        ids = np.arange(t * nodes_per_step, (t + 1) * nodes_per_step)
        m = int(edges_per_node * nodes_per_step)
        s = rng.choice(ids, size=m)
        d = rng.choice(ids, size=m)
        # homophily: rewire some edges from illicit sources to illicit targets
        bad = ids[is_illicit[ids]]
        rewire = is_illicit[s] & (rng.random(m) < 0.7)
        d[rewire] = rng.choice(bad, size=int(rewire.sum()))
        keep = s != d
        src_list.append(s[keep])
        dst_list.append(d[keep])
    edge_index = np.unique(np.vstack([np.concatenate(src_list), np.concatenate(dst_list)]), axis=1)

    y = np.where(is_illicit, ILLICIT, LICIT).astype(np.int64)
    hide = rng.random(n) < unknown_rate
    hide[np.arange(n_steps) * nodes_per_step] = False  # keep the guaranteed illicit node labelled
    hide[np.arange(n_steps) * nodes_per_step + 1] = False
    y[hide] = UNKNOWN

    return EllipticGraph(
        x=x,
        y=y,
        time_step=time_step,
        tx_id=np.arange(1_000_000, 1_000_000 + n, dtype=np.int64),
        edge_index=edge_index.astype(np.int64),
        feature_names=[f"f_{i}" for i in range(n_features)],
    )


def write_synthetic_raw(
    raw_dir: str | Path, seed: int = 0, n_steps: int = 6, nodes_per_step: int = 40
) -> Path:
    """Write CSVs in the exact raw Elliptic format (167 feature columns) for loader tests."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    n_feat = len(select_feature_columns("all"))
    g = make_synthetic_graph(
        n_steps=n_steps, nodes_per_step=nodes_per_step, n_features=n_feat, seed=seed
    )
    feats = pd.DataFrame(g.x, columns=feature_column_names()[2:])
    feats.insert(0, "time_step", g.time_step)
    feats.insert(0, "txId", g.tx_id)
    # shuffle rows so the loader's sort is exercised
    feats = feats.sample(frac=1.0, random_state=seed)
    feats.to_csv(raw / FEATURES_FILE, header=False, index=False)
    pd.DataFrame({"txId1": g.tx_id[g.edge_index[0]], "txId2": g.tx_id[g.edge_index[1]]}).to_csv(
        raw / EDGES_FILE, index=False
    )
    cls = np.select([g.y == ILLICIT, g.y == LICIT], ["1", "2"], default="unknown")
    pd.DataFrame({"txId": g.tx_id, "class": cls}).to_csv(raw / CLASSES_FILE, index=False)
    return raw
