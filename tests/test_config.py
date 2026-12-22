"""PLUMBING tests: config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from amlgraph.config import ExperimentConfig, SplitConfig, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_all_shipped_configs_load(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.name


def test_default_split_matches_paper_test_window() -> None:
    s = SplitConfig()
    assert s.test_steps == (35, 49)
    assert s.val_steps[1] == 34


@pytest.mark.parametrize(
    "train,val,test",
    [
        ((1, 30), (30, 34), (35, 49)),
        ((1, 30), (31, 34), (34, 49)),
        ((0, 30), (31, 34), (35, 49)),
        ((1, 30), (31, 34), (35, 50)),
    ],
)
def test_bad_splits_rejected(train, val, test) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        SplitConfig(train_steps=train, val_steps=val, test_steps=test)


def test_graph_flag() -> None:
    cfg = ExperimentConfig.model_validate({"name": "x", "model": {"name": "gcn"}})
    assert cfg.model.is_graph
    cfg = ExperimentConfig.model_validate({"name": "x", "model": {"name": "random_forest"}})
    assert not cfg.model.is_graph


def test_overrides_and_typos() -> None:
    cfg = load_config(CONFIGS / "gcn.yaml", ["data.feature_set=local", "model.params.hidden=16"])
    assert cfg.data.feature_set == "local"
    assert cfg.model.params["hidden"] == 16
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "gcn.yaml", ["train.learning_rate=0.1"])  # the field is "lr"
    with pytest.raises(ValueError, match="key=value"):
        load_config(CONFIGS / "gcn.yaml", ["seed"])


def test_refit_on_val_needs_a_fixed_threshold() -> None:
    with pytest.raises(ValidationError, match="refit_on_val"):
        load_config(CONFIGS / "rf.yaml", ["train.refit_on_val=true"])
