"""CORE tests for amlgraph.losses. The torch tests skip if the ``graph`` extra is missing."""

from __future__ import annotations

import numpy as np
import pytest

from amlgraph.losses import balanced_sample_weights, pos_weight_from_labels

pytestmark = pytest.mark.core


def test_pos_weight_ignores_unknown() -> None:
    y = np.array([1, 0, 0, 0, -1, -1, 1, 0, 0, 0])
    assert pos_weight_from_labels(y) == pytest.approx(6 / 2)


def test_pos_weight_no_positives_raises() -> None:
    with pytest.raises(ValueError):
        pos_weight_from_labels(np.array([0, 0, -1]))


def test_balanced_sample_weights_match_sklearn() -> None:
    from sklearn.utils.class_weight import compute_sample_weight

    y = np.array([0] * 9 + [1] * 3)
    np.testing.assert_allclose(balanced_sample_weights(y), compute_sample_weight("balanced", y))


def test_balanced_weights_equalise_class_mass() -> None:
    y = np.array([0] * 90 + [1] * 10)
    w = balanced_sample_weights(y)
    assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())


# ---- torch parts ---------------------------------------------------------------------------


def test_weighted_bce_matches_torch() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from amlgraph.losses import weighted_bce_with_logits

    g = torch.Generator().manual_seed(0)
    z = torch.randn(50, generator=g) * 3
    t = (torch.rand(50, generator=g) < 0.2).float()
    for red in ("mean", "sum", "none"):
        ours = weighted_bce_with_logits(z, t, 7.5, reduction=red)
        ref = F.binary_cross_entropy_with_logits(z, t, pos_weight=torch.tensor(7.5), reduction=red)
        torch.testing.assert_close(ours, ref)


def test_weighted_bce_stable_for_large_logits() -> None:
    torch = pytest.importorskip("torch")
    from amlgraph.losses import weighted_bce_with_logits

    z = torch.tensor([100.0, -100.0])
    t = torch.tensor([0.0, 1.0])
    out = weighted_bce_with_logits(z, t, 2.0, reduction="none")
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.tensor([100.0, 200.0]))


def test_focal_gamma0_no_alpha_is_bce() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from amlgraph.losses import focal_loss_with_logits

    z = torch.linspace(-4, 4, 21)
    t = (torch.arange(21) % 3 == 0).float()
    torch.testing.assert_close(
        focal_loss_with_logits(z, t, alpha=None, gamma=0.0),
        F.binary_cross_entropy_with_logits(z, t),
    )


def test_focal_downweights_easy_examples() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from amlgraph.losses import focal_loss_with_logits

    z = torch.tensor([4.0, 0.0])  # easy positive, hard positive
    t = torch.tensor([1.0, 1.0])
    focal = focal_loss_with_logits(z, t, alpha=None, gamma=2.0, reduction="none")
    bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    ratio = focal / bce
    torch.testing.assert_close(ratio, (1 - torch.sigmoid(z)) ** 2)
    assert ratio[0] < ratio[1]


def test_focal_alpha_weights_classes() -> None:
    torch = pytest.importorskip("torch")
    from amlgraph.losses import focal_loss_with_logits

    z = torch.tensor([0.0, 0.0])
    t = torch.tensor([1.0, 0.0])
    out = focal_loss_with_logits(z, t, alpha=0.25, gamma=0.0, reduction="none")
    torch.testing.assert_close(out[0] / out[1], torch.tensor(0.25 / 0.75))


def test_focal_gradients_flow() -> None:
    torch = pytest.importorskip("torch")
    from amlgraph.losses import focal_loss_with_logits

    z = torch.randn(10, requires_grad=True)
    t = (torch.rand(10) < 0.5).float()
    focal_loss_with_logits(z, t).backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()


def test_balanced_weights_reject_bad_labels() -> None:
    with pytest.raises(ValueError):
        balanced_sample_weights(np.array([0, 1, -1]))
    with pytest.raises(ValueError):
        balanced_sample_weights(np.array([0, 0]))


def test_make_loss_and_bad_reduction() -> None:
    torch = pytest.importorskip("torch")
    from amlgraph.losses import make_loss, weighted_bce_with_logits

    z, t = torch.tensor([0.0, 0.0]), torch.tensor([1.0, 0.0])
    log2 = float(np.log(2))
    assert make_loss("bce", 3.0)(z, t).item() == pytest.approx(log2)
    assert make_loss("weighted_bce", 3.0)(z, t).item() == pytest.approx((3 * log2 + log2) / 2)
    assert make_loss("focal", 3.0)(z, t).item() == pytest.approx(0.5 * 0.25 * log2)
    with pytest.raises(ValueError):
        make_loss("hinge", 1.0)
    with pytest.raises(ValueError):
        weighted_bce_with_logits(z, t, 1.0, reduction="median")  # type: ignore[arg-type]
