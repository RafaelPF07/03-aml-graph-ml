"""PLUMBING tests: tabular baselines fit and score."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from amlgraph.models.tabular import build_tabular_model, fit_tabular, predict_scores


@pytest.mark.parametrize("name", ["logreg", "random_forest", "hist_gb"])
def test_models_beat_prevalence(name: str, tiny_graph) -> None:  # type: ignore[no-untyped-def]
    g = tiny_graph
    lab = g.y >= 0
    train = lab & (g.time_step <= 7)
    test = lab & (g.time_step > 7)
    model = build_tabular_model(name, {"max_iter": 50} if name == "hist_gb" else {}, seed=0)
    fit_tabular(model, g.x[train], g.y[train])
    s = predict_scores(model, g.x[test])
    assert s.shape == (int(test.sum()),)
    assert np.all((s >= 0) & (s <= 1))
    assert average_precision_score(g.y[test], s) > g.y[test].mean() + 0.1


@pytest.mark.parametrize("name", ["logreg", "random_forest", "hist_gb"])
def test_sample_weights_accepted(name: str, tiny_graph) -> None:  # type: ignore[no-untyped-def]
    g = tiny_graph
    lab = g.y >= 0
    w = np.where(g.y[lab] == 1, 5.0, 1.0)
    model = build_tabular_model(name, {"max_iter": 20} if name == "hist_gb" else {}, seed=0)
    fit_tabular(model, g.x[lab], g.y[lab], sample_weight=w)
    assert predict_scores(model, g.x[lab]).shape == (int(lab.sum()),)


def test_unknown_model() -> None:
    with pytest.raises(ValueError):
        build_tabular_model("svm")
