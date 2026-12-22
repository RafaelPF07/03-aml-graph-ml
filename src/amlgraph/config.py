"""PLUMBING: experiment configuration (pydantic models loaded from YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

StepRange = tuple[int, int]  # inclusive (first, last)


class DataConfig(BaseModel):
    source: Literal["elliptic", "synthetic"] = "elliptic"
    raw_dir: Path = Path("data/raw/elliptic")
    feature_set: Literal["local", "all"] = "all"
    undirected: bool = True
    synthetic_seed: int = 0
    synthetic_steps: int = 49
    synthetic_nodes_per_step: int = 40


class SplitConfig(BaseModel):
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


class ModelConfig(BaseModel):
    name: Literal["logreg", "random_forest", "hist_gb", "gcn", "sage", "gat", "scratch_gcn"]
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_graph(self) -> bool:
        return self.name in {"gcn", "sage", "gat", "scratch_gcn"}


class TrainConfig(BaseModel):
    epochs: int = 300
    lr: float = 0.01
    weight_decay: float = 5e-4
    patience: int = 50
    loss: Literal["bce", "weighted_bce", "focal"] = "weighted_bce"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0


class EvalConfig(BaseModel):
    max_fpr: float = Field(default=0.01, gt=0.0, lt=1.0)
    threshold_rule: Literal["fixed_fpr", "max_f1", "fixed_0.5"] = "fixed_fpr"
    alert_budget_per_step: int | None = None
    shutdown_step: int = 43


class ExplainConfig(BaseModel):
    top_k_alerts: int = 20
    top_k_features: int = 5
    gnn_explainer_epochs: int = 100


class ExperimentConfig(BaseModel):
    name: str
    seed: int = 42
    output_dir: Path = Path("runs")
    data: DataConfig = Field(default_factory=DataConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)


def dump_config(cfg: ExperimentConfig) -> dict[str, Any]:
    return cfg.model_dump(mode="json")
