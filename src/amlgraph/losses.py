"""CORE (implemented by Claude at Rafael's request, see docs/DECISIONS.md D7): loss functions for a 1:9 class imbalance (illicit is ~10% of labelled).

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


def _reduce(loss: torch.Tensor, reduction: Reduction) -> torch.Tensor:
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"unknown reduction {reduction!r}")


def pos_weight_from_labels(y: np.ndarray) -> float:
    """Return n_negative / n_positive over labelled nodes (ignore y == -1).

    Raise ValueError if there are no positives. Pass the TRAIN labels only: the illicit rate of
    the validation and test periods is something a deployed model would not know yet.
    """
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0:
        raise ValueError("no illicit labels: pos_weight is undefined")
    return n_neg / n_pos


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Per-sample weights for sklearn ``fit(..., sample_weight=...)``, matching
    ``class_weight='balanced'``: w_c = n_samples / (n_classes * n_c).

    Input contains only 0/1 (caller has already removed unknowns). Output shape == y.shape.
    """
    y = np.asarray(y)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0/1; remove unknown nodes first")
    counts = np.bincount(y, minlength=2)
    if (counts == 0).any():
        raise ValueError("both classes must be present")
    class_weight = y.size / (2 * counts)
    return class_weight[y]


def weighted_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: float, reduction: Reduction = "mean"
) -> torch.Tensor:
    """Weighted BCE in logit space.

    Must match ``F.binary_cross_entropy_with_logits(logits, targets, pos_weight=tensor(pos_weight))``.
    Uses log p = logsigmoid(z) and log(1 - p) = logsigmoid(-z). With z = 100, sigmoid rounds to
    exactly 1 and log(1 - p) would be -inf; logsigmoid(-100) is just -100.
    """
    import torch.nn.functional as F

    loss = -(pos_weight * targets * F.logsigmoid(logits) + (1 - targets) * F.logsigmoid(-logits))
    return _reduce(loss, reduction)


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float | None = 0.25,
    gamma: float = 2.0,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Binary focal loss (Lin et al. 2017) in logit space. ``alpha=None`` means no alpha term.

    Per-element BCE is -log(p_t), so p_t = exp(-bce) and no separate sigmoid is needed. For an
    easy example with p_t = 0.95 and gamma = 2 the factor (1 - p_t)^2 is 0.0025.
    """
    bce = weighted_bce_with_logits(logits, targets, pos_weight=1.0, reduction="none")
    p_t = (-bce).exp()
    loss = (1 - p_t) ** gamma * bce
    if alpha is not None:
        loss = (alpha * targets + (1 - alpha) * (1 - targets)) * loss
    return _reduce(loss, reduction)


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
