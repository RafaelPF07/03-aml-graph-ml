"""PLUMBING: tabular baselines (no graph structure). Weber et al.'s random forest used
n_estimators=50 and max_features=50; those are the defaults here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def build_tabular_model(name: str, params: dict[str, Any] | None = None, seed: int = 42) -> Any:
    p = dict(params or {})
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=p.pop("max_iter", 2000), random_state=seed, **p),
        )
    if name == "random_forest":
        # max_features is capped to the number of columns in fit_tabular
        defaults: dict[str, Any] = {"n_estimators": 50, "max_features": 50, "n_jobs": -1}
        defaults.update(p)
        return RandomForestClassifier(random_state=seed, **defaults)
    if name == "hist_gb":
        defaults = {"max_iter": 300, "learning_rate": 0.05, "early_stopping": False}
        defaults.update(p)
        return HistGradientBoostingClassifier(random_state=seed, **defaults)
    raise ValueError(f"unknown tabular model {name!r}")


def fit_tabular(
    model: Any, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
) -> Any:
    """Fit, passing sample weights to the final estimator when given."""
    if isinstance(model, RandomForestClassifier) and isinstance(model.max_features, int):
        model.set_params(max_features=min(model.max_features, X.shape[1]))
    if sample_weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        last = model.steps[-1][0]
        return model.fit(X, y, **{f"{last}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


def predict_scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Probability of the illicit class (column for label 1)."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return np.asarray(proba[:, classes.index(1)], dtype=np.float64)
