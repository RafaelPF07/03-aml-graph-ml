"""PLUMBING test: SHAP wrapper for tree models. Skipped without the ``explain`` extra."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("shap")

from amlgraph.explain.attributions import tree_shap_values
from amlgraph.models.tabular import build_tabular_model, fit_tabular, predict_scores


def test_tree_shap_additivity(tiny_graph) -> None:  # type: ignore[no-untyped-def]
    g = tiny_graph
    lab = g.y >= 0
    model = build_tabular_model("random_forest", {"n_estimators": 20, "n_jobs": 1}, seed=0)
    fit_tabular(model, g.x[lab], g.y[lab])
    X = g.x[:10]
    vals, base = tree_shap_values(model, X)
    assert vals.shape == (10, g.x.shape[1])
    # SHAP values + base value reconstruct the predicted probability
    np.testing.assert_allclose(vals.sum(1) + base, predict_scores(model, X), atol=1e-6)
