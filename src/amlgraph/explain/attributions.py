"""PLUMBING: feature attributions from libraries.

- Tree models: SHAP TreeExplainer (exact for tree ensembles). Needs the ``explain`` extra.
- GNNs: PyG ``Explainer`` + ``GNNExplainer`` gives a per-feature mask and a per-edge mask for
  one node. Needs the ``graph`` extra. GNNExplainer is an optimisation, so results vary run to
  run; fix the seed and treat the output as a hint, not ground truth.

All functions return plain NumPy arrays so the core report logic does not depend on either
library.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FeatureContribution:
    name: str
    value: float  # the node's feature value
    attribution: float  # signed for SHAP (positive pushes towards illicit), >= 0 for GNNExplainer


def tree_shap_values(model: Any, X: np.ndarray) -> tuple[np.ndarray, float]:
    """SHAP values for the illicit class, shape (n, n_features), plus the expected value.

    Handles both SHAP output layouts: a list per class (older) and an (n, f, 2) array (newer).
    """
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    expected = explainer.expected_value
    if isinstance(values, list):
        vals = np.asarray(values[1])
    else:
        vals = np.asarray(values)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
    exp = np.atleast_1d(np.asarray(expected, dtype=float))
    base = float(exp[1] if exp.size > 1 else exp[0])
    return vals.astype(np.float64), base


def gnn_explainer_masks(
    model: Any,
    x: Any,
    edge_index: Any,
    node_idx: int,
    epochs: int = 100,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run GNNExplainer for one node.

    Returns (feature_importance (F,), edge_mask (E,)). ``model(x, edge_index)`` must return one
    logit per node (as every model in ``amlgraph.models.gnn`` does).
    """
    import torch
    from torch_geometric.explain import Explainer, GNNExplainer

    torch.manual_seed(seed)
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config={"mode": "binary_classification", "task_level": "node", "return_type": "raw"},
    )
    explanation = explainer(x, edge_index, index=int(node_idx))
    node_mask = explanation.node_mask.detach().cpu().numpy()  # (N, F)
    feat_importance = node_mask.sum(axis=0)
    edge_mask = explanation.edge_mask.detach().cpu().numpy()
    return feat_importance.astype(np.float64), edge_mask.astype(np.float64)


def top_feature_overlap(importances: np.ndarray, k: int = 5) -> float:
    """Mean pairwise Jaccard overlap of the top-``k`` feature sets, one row per seed.

    1.0 = every seed names the same features, 0.0 = no feature in common.
    """
    tops = [set(np.argsort(-np.abs(row), kind="stable")[:k].tolist()) for row in importances]
    pairs = list(itertools.combinations(tops, 2))
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs]))


def top_k_features(
    attributions: np.ndarray, values: np.ndarray, feature_names: list[str], k: int = 5
) -> list[FeatureContribution]:
    """Top ``k`` features by absolute attribution, largest first."""
    order = np.argsort(-np.abs(attributions), kind="stable")[:k]
    return [
        FeatureContribution(
            name=feature_names[i], value=float(values[i]), attribution=float(attributions[i])
        )
        for i in order
    ]
