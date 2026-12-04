"""Persist the training log so the loss curve is committed with the code."""

from __future__ import annotations

import json
from pathlib import Path


def save_log_history(log_history: list[dict], path: str | Path) -> Path:
    """Write the Trainer's log history (train and eval loss per step) as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log_history, indent=2), encoding="utf-8")
    return path
