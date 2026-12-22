"""PLUMBING: PyG graph models with a common interface ``forward(x, edge_index) -> logits (N,)``.

Weber et al. used a 2-layer GCN with a 100-dim hidden layer. These defaults follow that.
Requires the ``graph`` extra.
"""

from __future__ import annotations

import itertools
from typing import Any

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class _Stack(nn.Module):
    def __init__(self, convs: list[nn.Module], dropout: float) -> None:
        super().__init__()
        self.convs = nn.ModuleList(convs)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = torch.relu(x)
                x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return x.squeeze(-1)

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Hidden representation before the last layer (the "NE" features in Weber et al.)."""
        for conv in self.convs[:-1]:
            x = torch.relu(conv(x, edge_index))
        return x


def _dims(in_dim: int, hidden: int, num_layers: int) -> list[tuple[int, int]]:
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    sizes = [in_dim] + [hidden] * (num_layers - 1) + [1]
    return list(itertools.pairwise(sizes))


def build_gcn(in_dim: int, hidden: int = 100, num_layers: int = 2, dropout: float = 0.5) -> _Stack:
    return _Stack([GCNConv(i, o) for i, o in _dims(in_dim, hidden, num_layers)], dropout)


def build_sage(
    in_dim: int, hidden: int = 100, num_layers: int = 2, dropout: float = 0.5, aggr: str = "mean"
) -> _Stack:
    return _Stack(
        [SAGEConv(i, o, aggr=aggr) for i, o in _dims(in_dim, hidden, num_layers)], dropout
    )


def build_gat(
    in_dim: int, hidden: int = 32, num_layers: int = 2, dropout: float = 0.5, heads: int = 4
) -> _Stack:
    convs: list[nn.Module] = []
    dims = _dims(in_dim, hidden, num_layers)
    for k, (i, o) in enumerate(dims):
        last = k == len(dims) - 1
        in_k = i if k == 0 else hidden * heads
        convs.append(GATConv(in_k, o, heads=1 if last else heads, concat=not last, dropout=dropout))
    return _Stack(convs, dropout)


def build_graph_model(name: str, in_dim: int, params: dict[str, Any] | None = None) -> nn.Module:
    params = dict(params or {})
    if name == "gcn":
        return build_gcn(in_dim, **params)
    if name == "sage":
        return build_sage(in_dim, **params)
    if name == "gat":
        return build_gat(in_dim, **params)
    if name == "scratch_gcn":
        from amlgraph.models.gcn_scratch import ScratchGCN

        return ScratchGCN(
            in_dim, hidden_dim=params.get("hidden", 100), dropout=params.get("dropout", 0.5)
        )
    raise ValueError(f"unknown graph model {name!r}")
