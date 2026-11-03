"""Typed configs loaded from TOML files under ``configs/``."""

import os
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

REPO_ROOT = Path(os.environ.get("SWM_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
YyyyMmDd = Annotated[str, StringConstraints(pattern=r"^\d{8}$")]


class StrictModel(BaseModel):
    """Base for configs: unknown keys are errors, and loaded configs are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class JarConfig(StrictModel):
    version: str
    url: str
    sha256: Sha256
    size: int = Field(gt=0)
    path: Path


class PopulationConfig(StrictModel):
    size: int = Field(gt=0)
    seed: int
    clinician_seed: int
    state: str


class SyntheaConfig(StrictModel):
    java: Path
    jvm_args: list[str] = Field(default_factory=list)
    reference_date: YyyyMmDd
    end_date: YyyyMmDd
    raw_dir: Path
    tables: list[str] = Field(min_length=1)
    jar: JarConfig
    populations: dict[str, PopulationConfig]


def resolve(path: Path) -> Path:
    """Resolve a config path relative to the repo root."""
    return path if path.is_absolute() else REPO_ROOT / path


def load_config[M: BaseModel](model: type[M], path: Path | str) -> M:
    """Load a TOML file into ``model``. Relative paths are resolved against ``configs/``."""
    path = Path(path)
    if not path.is_absolute():
        path = CONFIG_DIR / path
    with path.open("rb") as f:
        return model.model_validate(tomllib.load(f))


def load_synthea_config(path: Path | str = "synthea.toml") -> SyntheaConfig:
    return load_config(SyntheaConfig, path)


Role = Literal["action", "observation", "context"]


class SplitConfig(StrictModel):
    salt: str
    test_only_populations: list[str] = Field(default_factory=list)


class DataConfig(StrictModel):
    end_date: datetime
    age_groups: list[int]
    exclude_observation_codes: list[str] = Field(default_factory=list)
    roles: dict[str, Role]
    splits: SplitConfig


def load_data_config(path: Path | str = "data.toml") -> DataConfig:
    cfg = load_config(DataConfig, path)
    if cfg.end_date.tzinfo is None:
        raise ValueError("end_date must be timezone-aware")
    return cfg


class TokenizerConfig(StrictModel):
    fit_population: str
    context_length: int = Field(gt=16)
    min_code_count: int = Field(gt=0)
    n_value_bins: int = Field(ge=2)
    max_text_values: int = Field(ge=1)
    gap_edges_days: list[float] = Field(min_length=1)
    age_edges: list[int] = Field(min_length=1)
    gap_quantiles: int = Field(ge=3)
    value_quantiles: int = Field(ge=3)
    min_gap_pool: int = Field(ge=1)


def load_tokenizer_config(path: Path | str = "tokenizer.toml") -> TokenizerConfig:
    return load_config(TokenizerConfig, path)


class EvalConfig(StrictModel):
    bootstrap_reps: int = Field(gt=0)
    bootstrap_seed: int
    calibration_bins: int = Field(ge=2)


class AgeOnlyConfig(StrictModel):
    n_knots: int = Field(ge=2)
    degree: int = Field(ge=1)
    C: float = Field(gt=0)


class LightGBMConfig(StrictModel):
    objective: str
    learning_rate: float = Field(gt=0)
    num_leaves: int = Field(gt=1)
    min_data_in_leaf: int = Field(gt=0)
    feature_fraction: float = Field(gt=0, le=1)
    bagging_fraction: float = Field(gt=0, le=1)
    lambda_l2: float = Field(ge=0)
    max_rounds: int = Field(gt=0)
    early_stopping_rounds: int = Field(gt=0)
    num_threads: int = Field(gt=0)
    deterministic: bool
    force_row_wise: bool


class BaselinesConfig(StrictModel):
    seed: int
    age_only: AgeOnlyConfig
    lightgbm: LightGBMConfig


def load_eval_config(path: Path | str = "eval.toml") -> EvalConfig:
    return load_config(EvalConfig, path)


def load_baselines_config(path: Path | str = "baselines.toml") -> BaselinesConfig:
    return load_config(BaselinesConfig, path)


# ---------------------------------------------------------------------- world model


class ArchConfig(StrictModel):
    n_layers: int = Field(gt=0)
    d_model: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    d_ff_mult: int = Field(gt=0)
    context_length: int = Field(gt=2)
    dropout: float = Field(ge=0, lt=1)
    rope_base: float = Field(gt=0)
    max_params: int = Field(gt=0)  # the model must stay under this size


class TrainConfig(StrictModel):
    tokens_per_step: int = Field(gt=0)
    micro_batch_tokens: int = Field(gt=0)
    lr: float = Field(gt=0)
    min_lr_ratio: float = Field(ge=0, le=1)
    warmup_steps: int = Field(ge=0)
    max_steps: int = Field(gt=0)
    weight_decay: float = Field(ge=0)
    betas: tuple[float, float]
    grad_clip: float = Field(gt=0)
    eval_every: int = Field(gt=0)
    patience: int = Field(gt=0)  # evaluations without improvement before stopping
    compile: bool = False


class ProbeConfig(StrictModel):
    c_grid: list[float] = Field(min_length=1)
    batch_tokens: int = Field(gt=0)
    max_gap_auroc: float = Field(gt=0)  # train-val AUROC gap that triggers the val-CV refit


class SimulateConfig(StrictModel):
    n_samples: int = Field(gt=0)
    temperature: float = Field(gt=0)
    max_new_tokens: int = Field(gt=0)  # per future; reaching it is a cap hit
    rows: int = Field(gt=0)  # concurrent sequences (a multiple of n_samples)
    reprefill_slack: int = Field(gt=0)  # tokens freed when the context fills
    seed: int


class WorldModelConfig(StrictModel):
    name: str
    tokenizer: str
    population: str
    seed: int
    model: ArchConfig
    train: TrainConfig
    probe: ProbeConfig
    simulate: SimulateConfig


def load_world_model_config(path: Path | str = "model/small.toml") -> WorldModelConfig:
    return load_config(WorldModelConfig, path)
