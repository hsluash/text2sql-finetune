"""Learning-rate schedule helpers (pure Python, no ML dependencies)."""

from __future__ import annotations

import math


def compute_warmup_steps(
    n_train: int,
    batch_size: int,
    grad_accum: int,
    epochs: float,
    warmup_ratio: float,
) -> int:
    """Convert a warmup *ratio* into an integer number of optimizer steps.

    ``TrainingArguments.warmup_ratio`` was removed in recent transformers releases,
    while an integer ``warmup_steps`` works in every version. Computing it ourselves
    keeps the config readable (a ratio) and the code version-independent.
    Assumes a single device, which is the Colab setup.
    """
    if warmup_ratio <= 0:
        return 0
    steps_per_epoch = math.ceil(n_train / (batch_size * grad_accum))
    total_steps = math.ceil(steps_per_epoch * epochs)
    return max(1, round(total_steps * warmup_ratio))
