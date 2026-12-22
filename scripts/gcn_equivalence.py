"""Train the scratch GCN and PyG's GCN from the SAME initial weights and dropout stream.

uv run python scripts/gcn_equivalence.py

The two ordinary runs with seed 42 (configs/gcn.yaml, configs/scratch_gcn.yaml) start from
different random weights, because the libraries draw them in a different order. This script removes
that difference, so any gap left is due to the layers themselves (or to float rounding).
"""

from __future__ import annotations

import numpy as np
import torch

from amlgraph.config import load_config
from amlgraph.data import subgraph, to_undirected
from amlgraph.losses import make_loss, pos_weight_from_labels
from amlgraph.metrics import pr_auc
from amlgraph.models.gnn import build_graph_model
from amlgraph.pipeline import load_data, make_split
from amlgraph.train import predict_scores, set_seed, train_full_batch

# scratch parameter name -> PyG parameter name
PARAMS = {
    "conv1.lin.weight": "convs.0.lin.weight",
    "conv1.bias": "convs.0.bias",
    "conv2.lin.weight": "convs.1.lin.weight",
    "conv2.bias": "convs.1.bias",
}


def main() -> None:
    cfg = load_config("configs/gcn.yaml")
    g = load_data(cfg)
    split = make_split(cfg, g)
    x = torch.from_numpy(g.x)
    train_rows = x[torch.from_numpy(split.train)]
    x = (x - train_rows.mean(0)) / train_rows.std(0).clamp_min(1e-6)
    edges = to_undirected(g.edge_index)
    past, past_edges = subgraph(edges, g.time_step <= split.val_steps[1])
    loss = make_loss(cfg.train.loss, pos_weight_from_labels(g.y[split.train]))

    set_seed(cfg.seed)
    pyg = build_graph_model("gcn", x.shape[1], cfg.model.params)
    scratch = build_graph_model("scratch_gcn", x.shape[1], cfg.model.params)
    start = pyg.state_dict()
    scratch.load_state_dict({ours: start[theirs] for ours, theirs in PARAMS.items()})

    scores = {}
    for name, model in (("pyg", pyg), ("scratch", scratch)):
        set_seed(cfg.seed)
        result = train_full_batch(
            model,
            x[torch.from_numpy(past)],
            torch.from_numpy(past_edges),
            torch.from_numpy(g.y[past]),
            torch.from_numpy(split.train[past]),
            torch.from_numpy(split.val[past]),
            loss,
            epochs=cfg.train.epochs,
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            patience=cfg.train.patience,
        )
        scores[name] = predict_scores(model, x, torch.from_numpy(edges))
        test = pr_auc(g.y[split.test], scores[name][split.test])
        first = result.history["train_loss"].iloc[0]
        print(
            f"{name}: first loss {first:.6f}, best epoch {result.best_epoch}, "
            f"val PR-AUC {result.best_val_metric:.4f}, test PR-AUC {test:.4f}"
        )
    print(
        f"largest score difference on any node: {np.abs(scores['pyg'] - scores['scratch']).max():.2e}"
    )


if __name__ == "__main__":
    main()
