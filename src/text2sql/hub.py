"""Helpers for using the Hugging Face Hub as durable checkpoint storage."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

LAST_CHECKPOINT_DIR = "last-checkpoint"


def fetch_last_checkpoint(repo_id: str, output_dir: str) -> str | None:
    """Download ``last-checkpoint/`` from the Hub repo so training can resume.

    Returns the local path, or ``None`` if the repo has no checkpoint yet.
    """
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{LAST_CHECKPOINT_DIR}/*"],
            local_dir=output_dir,
        )
    except Exception as exc:  # repo missing, no network, etc. -> start fresh
        logger.warning("Could not fetch a checkpoint from %s (%s). Starting fresh.", repo_id, exc)
        return None
    path = Path(output_dir) / LAST_CHECKPOINT_DIR
    return str(path) if path.exists() else None
