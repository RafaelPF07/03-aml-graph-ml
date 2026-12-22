"""PLUMBING: experiment configuration (pydantic models loaded from YAML)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

StepRange = tuple[int, int]  # inclusive (first, last)


class _Strict(BaseModel):
    """Reject unknown keys, so a misspelt setting fails instead of silently doing nothing."""

    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    source: Literal["elliptic", "synthetic"] = "elliptic"
    raw_dir: Path = Path("data/raw/elliptic")
    feature_set: Literal["local", "all"] = "all"
    undirected: bool = True
    synthetic_seed: int = 0
    synthetic_steps: int = 49
    synthetic_nodes_per_step: int = 40


class SplitConfig(_Strict):
    """Inclusive time-step ranges. Default mirrors Weber et al.: test = steps 35-49."""

    train_steps: StepRange = (1, 30)
    val_steps: StepRange = (31, 34)
    test_steps: StepRange = (35, 49)
    labelled_only: bool = True

    @field_validator("train_steps", "val_steps", "test_steps")
    @classmethod
    def _valid_range(cls, v: StepRange) -> StepRange:
        lo, hi = v
        if not (1 <= lo <= hi <= 49):
            raise ValueError(f"step range {v} must satisfy 1 <= first <= last <= 49")
        return v

    @model_validator(mode="after")
    def _ordered(self) -> SplitConfig:
        if not (self.train_steps[1] < self.val_steps[0] and self.val_steps[1] < self.test_steps[0]):
            raise ValueError("ranges must be ordered train < val < test with no overlap")
        return self


class ModelConfig(_Strict):
    name: Literal["logreg", "random_forest", "hist_gb", "gcn", "sage", "gat", "scratch_gcn"]
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_graph(self) -> bool:
        return self.name in {"gcn", "sage", "gat", "scratch_gcn"}


class TrainConfig(_Strict):
    epochs: int = 300
    lr: float = 0.01
    weight_decay: float = 5e-4
    patience: int = 50
    loss: Literal["bce", "weighted_bce", "focal"] = "weighted_bce"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    # Tabular only: after validation metrics are taken, refit on train + val before scoring test.
    # Used for the paper replication (Weber et al. train on steps 1-34).
    refit_on_val: bool = False


class EvalConfig(_Strict):
    max_fpr: float = Field(default=0.01, gt=0.0, lt=1.0)
    threshold_rule: Literal["fixed_fpr", "max_f1", "fixed_0.5"] = "fixed_fpr"
    alert_budget_per_step: int | None = None
    shutdown_step: int = 43
    # False for hyperparameter tuning: test metrics are neither computed nor written.
    use_test: bool = True


class ExplainConfig(_Strict):
    top_k_alerts: int = 20
    top_k_features: int = 5
    gnn_explainer_epochs: int = 100
    # GNN only: re-run GNNExplainer with each seed on the top alerts and compare top features.
    stability_alerts: int = 0
    stability_seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])


class ExperimentConfig(_Strict):
    name: str
    seed: int = 42
    output_dir: Path = Path("runs")
    data: DataConfig = Field(default_factory=DataConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)

    @model_validator(mode="after")
    def _refit_needs_fixed_threshold(self) -> ExperimentConfig:
        if self.train.refit_on_val and (
            self.model.is_graph or self.eval.threshold_rule != "fixed_0.5"
        ):
            raise ValueError(
                "refit_on_val needs a tabular model and threshold_rule fixed_0.5: a threshold "
                "chosen on validation does not transfer to a model trained on validation"
            )
        return self


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> ExperimentConfig:
    """Load a YAML config. ``overrides`` are ``dotted.key=value`` strings, values parsed as YAML."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not of the form key=value")
        *parents, leaf = key.split(".")
        node = raw
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return ExperimentConfig.model_validate(raw)


def dump_config(cfg: ExperimentConfig) -> dict[str, Any]:
    return cfg.model_dump(mode="json")
