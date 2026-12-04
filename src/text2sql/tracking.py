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


def summarize_training(log_history: list[dict]) -> dict:
    """Headline numbers from the Trainer log: runtime, last train/eval loss, steps."""
    train_losses = [e["loss"] for e in log_history if "loss" in e]
    eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]
    final = next((e for e in reversed(log_history) if "train_runtime" in e), {})
    steps = max((e["step"] for e in log_history if "step" in e), default=0)
    return {
        "train_runtime_minutes": round(final["train_runtime"] / 60, 1)
        if "train_runtime" in final
        else None,
        "total_steps": steps,
        "first_train_loss": round(train_losses[0], 4) if train_losses else None,
        "last_train_loss": round(train_losses[-1], 4) if train_losses else None,
        "first_eval_loss": round(eval_losses[0], 4) if eval_losses else None,
        "last_eval_loss": round(eval_losses[-1], 4) if eval_losses else None,
    }
