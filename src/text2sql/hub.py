"""Helpers for using the Hugging Face Hub as durable checkpoint storage."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

LAST_CHECKPOINT_DIR = "last-checkpoint"


def fetch_last_checkpoint(repo_id: str, output_dir: str) -> str | None:
    """Download ``last-checkpoint/`` from the Hub repo so training can resume.

    Returns the local path, or ``None`` if the repo or its checkpoint does not
    exist yet. Any other failure (no network, bad token, ...) raises: silently
    starting fresh would overwrite the good checkpoint on the Hub at the next save.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{LAST_CHECKPOINT_DIR}/*"],
            local_dir=output_dir,
        )
    except RepositoryNotFoundError:
        logger.warning("Hub repo %s not found (or not accessible). Starting fresh.", repo_id)
        return None
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the checkpoint from {repo_id}: {exc}. Not starting from "
            "scratch, because that would overwrite the Hub checkpoint. Check HF_TOKEN and "
            "the network, then retry, or run without --resume to really start over."
        ) from exc
    path = Path(output_dir) / LAST_CHECKPOINT_DIR
    return str(path) if path.exists() else None
