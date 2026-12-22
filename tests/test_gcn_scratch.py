"""CORE tests for the from-scratch GCN layer. Skipped without the ``graph`` extra."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.nn import GCNConv  # noqa: E402

from amlgraph.models.gcn_scratch import ScratchGCN, ScratchGCNLayer, normalized_adjacency  # noqa: E402

pytestmark = [
    pytest.mark.core,
    pytest.mark.graph,
]


def _dense_reference(edge_index: np.ndarray, n: int) -> np.ndarray:
    A = np.zeros((n, n))
    A[edge_index[0], edge_index[1]] = 1.0
    A_tilde = A + np.eye(n)
    d = A_tilde.sum(1)
    D_inv_sqrt = np.diag(1 / np.sqrt(d))
    return D_inv_sqrt @ A_tilde @ D_inv_sqrt


def test_normalized_adjacency_path_graph(path_graph_edges: np.ndarray) -> None:
    a = normalized_adjacency(torch.from_numpy(path_graph_edges), 4)
    assert a.is_sparse
    np.testing.assert_allclose(
        a.to_dense().numpy(), _dense_reference(path_graph_edges, 4), atol=1e-6
    )
    # hand-checked entries: deg = [2, 3, 3, 2] including self loops
    assert a.to_dense()[0, 0].item() == pytest.approx(1 / 2)
    assert a.to_dense()[0, 1].item() == pytest.approx(1 / np.sqrt(6))


def test_normalized_adjacency_isolated_node() -> None:
    ei = torch.tensor([[0, 1], [1, 0]])
    a = normalized_adjacency(ei, 3).to_dense()
    assert a[2, 2].item() == pytest.approx(1.0)
    assert torch.allclose(a, a.T)


def test_layer_matches_pyg(path_graph_edges: np.ndarray) -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 5)
    ei = torch.from_numpy(path_graph_edges)
    ours = ScratchGCNLayer(5, 3)
    ref = GCNConv(5, 3)
    with torch.no_grad():
        ref.lin.weight.copy_(ours.lin.weight)
        ref.bias.copy_(torch.randn(3))
        ours.bias.copy_(ref.bias)
    out = ours(x, normalized_adjacency(ei, 4))
    torch.testing.assert_close(out, ref(x, ei), atol=1e-5, rtol=1e-5)


def test_scratch_model_trains(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    from amlgraph.data import to_undirected

    g = tiny_graph
    x = torch.from_numpy(g.x)
    ei = torch.from_numpy(to_undirected(g.edge_index))
    y = torch.from_numpy(g.y).float()
    mask = torch.from_numpy(g.y >= 0)
    model = ScratchGCN(x.shape[1], hidden_dim=16, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, ei)[mask], y[mask])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.8


def test_matches_pyg_on_random_graph_with_duplicate_edges() -> None:
    torch.manual_seed(1)
    half = torch.randint(0, 30, (2, 60))
    half = half[:, half[0] != half[1]]
    ei = torch.cat([half, half.flip(0)], dim=1)  # undirected, some pairs repeated
    x = torch.randn(30, 5)
    ours, ref = ScratchGCNLayer(5, 3, bias=False), GCNConv(5, 3, bias=False)
    with torch.no_grad():
        ref.lin.weight.copy_(ours.lin.weight)
    out = ours(x, normalized_adjacency(ei, 30))
    torch.testing.assert_close(out, ref(x, ei), atol=1e-5, rtol=1e-5)


def test_training_from_same_weights_tracks_pyg(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    """Same start, same dropout stream: gradients and updates must agree, not only one forward."""
    from amlgraph.data import to_undirected
    from amlgraph.models.gnn import build_gcn

    g = tiny_graph
    x, ei = torch.from_numpy(g.x), torch.from_numpy(to_undirected(g.edge_index))
    mask = torch.from_numpy(g.y >= 0)
    y = torch.from_numpy(g.y).float()[mask]
    torch.manual_seed(0)
    ref, ours = build_gcn(x.shape[1], hidden=16), ScratchGCN(x.shape[1], hidden_dim=16)
    with torch.no_grad():
        for mine, theirs in ((ours.conv1, ref.convs[0]), (ours.conv2, ref.convs[1])):
            mine.lin.weight.copy_(theirs.lin.weight)
            mine.bias.copy_(theirs.bias)
    outputs = []
    for model in (ref, ours):
        torch.manual_seed(1)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(20):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(model(x, ei)[mask], y).backward()
            opt.step()
        outputs.append(model.eval()(x, ei))
    torch.testing.assert_close(outputs[0], outputs[1], atol=1e-3, rtol=1e-3)
