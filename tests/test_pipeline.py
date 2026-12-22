"""End-to-end tests on synthetic data. They call core modules, so they xfail until the core is
written. When these pass, the whole project works on synthetic data."""

from __future__ import annotations

from pathlib import Path

import pytest

from amlgraph.config import ExperimentConfig
from amlgraph.pipeline import run_experiment
from amlgraph.tracking import Tracker

pytestmark = pytest.mark.xfail(
    reason="core: not implemented yet", raises=NotImplementedError, strict=False
)


def _cfg(model: str, tmp_path: Path, **model_params: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": f"smoke_{model}",
            "seed": 0,
            "output_dir": str(tmp_path / "runs"),
            "data": {"source": "synthetic", "synthetic_steps": 49, "synthetic_nodes_per_step": 30},
            "model": {"name": model, "params": model_params},
            "train": {"epochs": 40, "patience": 20, "loss": "weighted_bce"},
            "eval": {"max_fpr": 0.05},
            "explain": {"top_k_alerts": 3, "gnn_explainer_epochs": 5},
        }
    )


@pytest.mark.parametrize("model", ["logreg", "random_forest"])
def test_tabular_end_to_end(model: str, tmp_path: Path) -> None:
    cfg = _cfg(model, tmp_path, **({"n_estimators": 20} if model == "random_forest" else {}))
    out = run_experiment(cfg, Tracker(cfg.output_dir))
    assert out.test.summary["pr_auc"] > 0.3
    assert (out.run_dir / "per_step.csv").exists()
    assert (out.run_dir / "alerts" / "index.csv").exists()
    assert (out.run_dir / "plots" / "f1_by_step.png").exists()


@pytest.mark.graph
def test_gcn_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch_geometric")
    cfg = _cfg("gcn", tmp_path, hidden=16)
    out = run_experiment(cfg, Tracker(cfg.output_dir))
    assert (out.run_dir / "history.csv").exists()
    assert out.test.summary["pr_auc"] > 0.2
