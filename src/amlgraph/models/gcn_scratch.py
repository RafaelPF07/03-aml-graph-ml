"""CORE (implemented by Claude at Rafael's request, see docs/DECISIONS.md D7): one GCN layer from scratch in plain PyTorch, before switching to PyG.

Kipf & Welling (2017) propagation rule for one layer:

    H' = sigma( A_hat @ H @ W + b )
    A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}
    D_tilde = diag( row sums of (A + I) )

So A_hat[i, j] = 1 / sqrt(deg_i * deg_j) for each edge (and self loop), where deg counts the
self loop. Each node's new representation is a degree-normalised average of its neighbours'
(and its own) transformed features.

Do it with a sparse matrix: Elliptic has ~204k nodes, a dense A would need 204k^2 floats
(~166 GB in float32). Build a ``torch.sparse_coo_tensor`` with indices = edges + self loops and
values = 1/sqrt(deg_src * deg_dst), then use ``torch.sparse.mm(A_hat, H @ W)``.

Assumes ``edge_index`` is already undirected (both directions present). The data loader does
this by default; see ``amlgraph.data.to_undirected``. On a directed graph the row sums count one
direction only, so A_hat would no longer be symmetric in the way the derivation assumes.

The test compares your layer with ``torch_geometric.nn.GCNConv`` using the same weights.
"""

from __future__ import annotations

import torch
from torch import nn


def normalized_adjacency(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Return A_hat = D^-1/2 (A + I) D^-1/2 as a coalesced sparse COO tensor (num_nodes x num_nodes).

    ``edge_index``: LongTensor (2, E), row 0 = source, row 1 = target, undirected, no self loops.

    Steps:
    1. append self loops (i, i) for every node;
    2. degree of each node = number of entries in its row (use ``torch.bincount`` with minlength);
    3. value for entry (i, j) = deg[i]^-1/2 * deg[j]^-1/2;
    4. ``torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()``.

    Duplicate edges are counted twice, in the degree and in the entry (``coalesce`` sums them).
    That matches PyG; ``to_undirected`` has already removed duplicates in practice.
    """
    loops = torch.arange(num_nodes, device=edge_index.device)
    indices = torch.cat([edge_index, torch.stack([loops, loops])], dim=1)
    row, col = indices
    deg = torch.bincount(row, minlength=num_nodes)  # >= 1 everywhere because of the self loops
    inv_sqrt = deg.to(torch.float32).pow(-0.5)
    values = inv_sqrt[row] * inv_sqrt[col]
    return torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce()


class ScratchGCNLayer(nn.Module):
    """One GCN layer: ``A_hat @ (x W) + b``."""

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)  # W, applied as x @ W.T
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        """x: (N, in_dim), a_hat: sparse (N, N) from ``normalized_adjacency``. Returns (N, out_dim).

        No activation here (the model applies it). Order: transform first (N x out is cheaper
        than N x in when out < in), then propagate, then add bias.
        """
        h = torch.sparse.mm(a_hat, self.lin(x))
        return h if self.bias is None else h + self.bias


class ScratchGCN(nn.Module):
    """PLUMBING: two-layer GCN built from ``ScratchGCNLayer``. Outputs one logit per node.

    ``a_hat`` is computed once per graph and cached on the module (the graph is fixed).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 100, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = ScratchGCNLayer(in_dim, hidden_dim)
        self.conv2 = ScratchGCNLayer(hidden_dim, 1)
        self.dropout = dropout
        self._a_hat: torch.Tensor | None = None
        self._a_key: tuple[int, int] | None = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        key = (int(edge_index.data_ptr()), int(x.shape[0]))
        if self._a_hat is None or self._a_key != key:
            self._a_hat = normalized_adjacency(edge_index, x.shape[0])
            self._a_key = key
        h = torch.relu(self.conv1(x, self._a_hat))
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, self._a_hat).squeeze(-1)
