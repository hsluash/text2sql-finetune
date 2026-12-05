from pathlib import Path

import pytest
from pydantic import ValidationError

from text2sql.config import Config, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "train.yaml"


def test_shipped_config_is_valid():
    cfg = load_config(CONFIG_PATH)
    assert cfg.model.base_model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.training.hub_model_id is None


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"training": {"learning_rat": 1e-4}})
