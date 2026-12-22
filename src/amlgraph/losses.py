"""CORE (Rafael writes): loss functions for a 1:9 class imbalance (illicit is ~10% of labelled).

All torch losses take raw logits (shape (n,)) and float targets in {0., 1.}. Work in logit space
for numerical stability: never call sigmoid then log yourself.

Formulas (p = sigmoid(z), y in {0,1}):

    BCE                = -[ y log p + (1-y) log(1-p) ]
    weighted BCE       = -[ w_pos * y log p + (1-y) log(1-p) ]          w_pos = n_neg / n_pos
    focal (Lin et al.) = -alpha_t * (1 - p_t)^gamma * log(p_t)
                         p_t     = p if y = 1 else 1 - p
                         alpha_t = alpha if y = 1 else 1 - alpha

Focal with gamma = 0 and alpha = None is plain BCE. Use that as a test.

``torch`` is imported inside functions so this module imports without the ``graph`` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import torch

Reduction = Literal["mean", "sum", "none"]


def pos_weight_from_labels(y: np.ndarray) -> float:
    """Return n_negative / n_positive over labelled nodes (ignore y == -1).

    Raise ValueError if there are no positives. On Elliptic train steps this is about 9-10.
    Hint: compute from the TRAIN mask only. Why would using all labels be leakage?
    """
    raise NotImplementedError("Rafael: count y == 0 and y == 1 (ignore -1), return ratio")


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Per-sample weights for sklearn ``fit(..., sample_weight=...)``, matching
    ``class_weight='balanced'``: w_c = n_samples / (n_classes * n_c).

    Input contains only 0/1 (caller has already removed unknowns). Output shape == y.shape.
    """
    raise NotImplementedError("Rafael: count classes, map each sample to its class weight")


def weighted_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: float, reduction: Reduction = "mean"
) -> torch.Tensor:
    """Weighted BCE in logit space.

    Must match ``F.binary_cross_entropy_with_logits(logits, targets, pos_weight=tensor(pos_weight))``.
    Write it yourself first using ``F.logsigmoid`` (log p = logsigmoid(z), log(1-p) = logsigmoid(-z)),
    then check against the library in a test.
    """
    raise NotImplementedError("Rafael: -(w*y*logsigmoid(z) + (1-y)*logsigmoid(-z)), then reduce")


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float | None = 0.25,
    gamma: float = 2.0,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Binary focal loss (Lin et al. 2017) in logit space. ``alpha=None`` means no alpha term.

    Hints: ce = BCE-with-logits per element (reduction='none'); p_t = exp(-ce);
    loss = alpha_t * (1 - p_t)**gamma * ce. Predict before you test: for an easy example with
    p_t = 0.95 and gamma = 2, by what factor is the loss down-weighted relative to BCE?
    """
    raise NotImplementedError("Rafael: implement focal loss via per-element BCE and p_t = exp(-ce)")


def make_loss(name: str, pos_weight: float, alpha: float = 0.25, gamma: float = 2.0):  # type: ignore[no-untyped-def]
    """PLUMBING helper: return ``fn(logits, targets) -> loss`` for the configured loss name."""
    import torch.nn.functional as F

    if name == "bce":
        return lambda z, t: F.binary_cross_entropy_with_logits(z, t)
    if name == "weighted_bce":
        return lambda z, t: weighted_bce_with_logits(z, t, pos_weight)
    if name == "focal":
        return lambda z, t: focal_loss_with_logits(z, t, alpha=alpha, gamma=gamma)
    raise ValueError(f"unknown loss {name!r}")
