"""Typed experiment configuration loaded from YAML.

Pydantic validates the file at start-up, so a typo in ``configs/train.yaml``
fails immediately with a clear message instead of halfway through training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    # Unknown keys are errors: protects against silently ignored typos.
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    dataset_id: str = "b-mc2/sql-create-context"
    train_size: int = Field(5000, gt=0)
    val_size: int = Field(200, gt=0)
    test_size: int = Field(200, gt=0)
    seed: int = 42


class ModelConfig(_Strict):
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_length: int = Field(512, gt=0)


class LoraSettings(_Strict):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class TrainingConfig(_Strict):
    output_dir: str = "outputs/qwen2.5-1.5b-text2sql"
    hub_model_id: str | None = None
    hub_private: bool = False
    num_train_epochs: float = 2
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    fp16: bool = True
    bf16: bool = False
    seed: int = 42
    # "tensorboard" also uploads loss curves to the Hub model page; "none" disables logging.
    report_to: Literal["none", "tensorboard"] = "tensorboard"


class EvalConfig(_Strict):
    batch_size: int = 16
    max_new_tokens: int = 128
    results_dir: str = "results"


class Config(_Strict):
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoraSettings = Field(default_factory=LoraSettings)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.model_validate(raw)
