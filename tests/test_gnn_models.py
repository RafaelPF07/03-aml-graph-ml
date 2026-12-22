"""PLUMBING tests: PyG models, training loop and GNNExplainer wrapper.

Skipped without the ``graph`` extra. These use torch's built-in BCE so they do not depend on
Rafael's core modules.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from amlgraph.data import to_pyg_data, to_undirected  # noqa: E402
from amlgraph.explain.attributions import gnn_explainer_masks  # noqa: E402
from amlgraph.models.gnn import build_graph_model  # noqa: E402
from amlgraph.train import predict_scores, set_seed, train_full_batch  # noqa: E402

pytestmark = pytest.mark.graph


def _tensors(g):  # type: ignore[no-untyped-def]
    x = torch.from_numpy(g.x)
    ei = torch.from_numpy(to_undirected(g.edge_index))
    y = torch.from_numpy(g.y)
    lab = g.y >= 0
    train = torch.from_numpy(lab & (g.time_step <= 6))
    val = torch.from_numpy(lab & (g.time_step > 6) & (g.time_step <= 8))
    return x, ei, y, train, val


@pytest.mark.parametrize("name", ["gcn", "sage", "gat"])
def test_forward_shape(name: str, tiny_graph) -> None:  # type: ignore[no-untyped-def]
    x, ei, *_ = _tensors(tiny_graph)
    model = build_graph_model(name, x.shape[1], {"hidden": 8})
    assert model(x, ei).shape == (tiny_graph.num_nodes,)


@pytest.mark.parametrize("name", ["gcn", "sage", "gat"])
def test_training_improves_val_pr_auc(name: str, tiny_graph) -> None:  # type: ignore[no-untyped-def]
    set_seed(0)
    x, ei, y, train, val = _tensors(tiny_graph)
    model = build_graph_model(name, x.shape[1], {"hidden": 16})
    res = train_full_batch(
        model,
        x,
        ei,
        y,
        train,
        val,
        loss_fn=torch.nn.functional.binary_cross_entropy_with_logits,
        epochs=60,
        lr=0.02,
        patience=30,
        log_every=0,
    )
    prevalence = float(y[val].float().mean())
    assert res.best_val_metric > prevalence + 0.1
    assert 1 <= res.best_epoch <= 60
    assert list(res.history.columns) == ["epoch", "train_loss", "val_metric"]
    s = predict_scores(model, x, ei)
    assert s.shape == (tiny_graph.num_nodes,)
    assert np.all((s >= 0) & (s <= 1))


def test_train_rejects_unknown_in_mask(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    x, ei, y, _, val = _tensors(tiny_graph)
    bad_train = torch.ones(len(y), dtype=torch.bool)
    model = build_graph_model("gcn", x.shape[1], {"hidden": 4})
    with pytest.raises(ValueError):
        train_full_batch(
            model,
            x,
            ei,
            y,
            bad_train,
            val,
            torch.nn.functional.binary_cross_entropy_with_logits,
            epochs=1,
        )


def test_to_pyg_data(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    d = to_pyg_data(tiny_graph)
    assert d.num_nodes == tiny_graph.num_nodes
    assert d.x.shape == (tiny_graph.num_nodes, 8)
    assert d.is_undirected()


def test_gnn_explainer_masks(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    x, ei, *_ = _tensors(tiny_graph)
    model = build_graph_model("gcn", x.shape[1], {"hidden": 8})
    model.eval()
    feat, edge = gnn_explainer_masks(model, x, ei, node_idx=0, epochs=5)
    assert feat.shape == (x.shape[1],)
    assert edge.shape == (ei.shape[1],)
    assert np.all(feat >= 0)
