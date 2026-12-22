"""PLUMBING: full-batch GNN training loop with early stopping on a validation metric.

Elliptic fits in memory on a laptop CPU (204k nodes x 165 features ~ 135 MB float32), so the
whole graph goes through the model each epoch. Only nodes in ``train_mask`` enter the loss.
Requires the ``graph`` extra.
"""

from __future__ import annotations

import copy
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

log = logging.getLogger(__name__)

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
ValMetric = Callable[[np.ndarray, np.ndarray], float]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainResult:
    best_epoch: int
    best_val_metric: float
    history: pd.DataFrame
    state_dict: dict[str, torch.Tensor] = field(repr=False, default_factory=dict)


def train_full_batch(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    loss_fn: LossFn,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    patience: int = 50,
    val_metric: ValMetric = average_precision_score,
    log_every: int = 25,
) -> TrainResult:
    """Train, keep the weights from the epoch with the best validation metric, restore them.

    ``y`` may contain -1 for unknown; masks must already exclude those nodes.
    The default validation metric is sklearn's average precision (PR-AUC) so this loop does not
    depend on the core metrics module.
    """
    if bool((y[train_mask] < 0).any()) or bool((y[val_mask] < 0).any()):
        raise ValueError("train/val masks include unlabelled nodes (y == -1)")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    y_float = y.float()
    y_val = y[val_mask].cpu().numpy()
    best = (-np.inf, -1)
    best_state = copy.deepcopy(model.state_dict())
    rows = []
    since_best = 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, edge_index)
        loss = loss_fn(logits[train_mask], y_float[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_scores = torch.sigmoid(model(x, edge_index)[val_mask]).cpu().numpy()
        metric = float(val_metric(y_val, val_scores))
        rows.append({"epoch": epoch, "train_loss": float(loss.item()), "val_metric": metric})
        if metric > best[0]:
            best = (metric, epoch)
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
        if log_every and epoch % log_every == 0:
            log.info("epoch %d loss %.4f val %.4f", epoch, loss.item(), metric)
        if since_best >= patience:
            log.info("early stop at epoch %d (best %d)", epoch, best[1])
            break
    model.load_state_dict(best_state)
    return TrainResult(
        best_epoch=best[1],
        best_val_metric=best[0],
        history=pd.DataFrame(rows),
        state_dict=best_state,
    )


@torch.no_grad()
def predict_scores(model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor) -> np.ndarray:
    """Sigmoid scores for every node (N,)."""
    model.eval()
    return torch.sigmoid(model(x, edge_index)).cpu().numpy().astype(np.float64)
