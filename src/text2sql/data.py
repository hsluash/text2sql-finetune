"""Dataset loading, de-duplication, deterministic splitting and formatting."""

from __future__ import annotations

import random
from dataclasses import dataclass

from text2sql.config import DataConfig
from text2sql.prompts import build_messages

REQUIRED_COLUMNS = ("question", "context", "answer")


@dataclass(frozen=True)
class Splits:
    train: list[dict]
    val: list[dict]
    test: list[dict]


def validate_rows(rows: list[dict]) -> None:
    """Fail early, with a clear message, if the dataset does not have the expected columns."""
    if not rows:
        raise ValueError("Dataset is empty.")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def dedupe(rows: list[dict]) -> list[dict]:
    """Drop exact duplicates (same question, schema and answer), keeping order."""
    seen: set[tuple[str, str, str]] = set()
    unique = []
    for row in rows:
        key = (row["question"], row["context"], row["answer"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def split_rows(rows: list[dict], cfg: DataConfig) -> Splits:
    """Shuffle with a fixed seed and cut disjoint test / val / train slices."""
    validate_rows(rows)
    rows = dedupe(rows)
    needed = cfg.train_size + cfg.val_size + cfg.test_size
    if len(rows) < needed:
        raise ValueError(f"Need {needed} unique rows but only {len(rows)} are available.")
    # Shuffle indices with a private, seeded RNG so the split is identical on every machine
    # and does not disturb the global random state.
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)
    shuffled = [rows[i] for i in order]
    # Disjoint slices: test is cut first so it can never overlap with val or train.
    test = shuffled[: cfg.test_size]
    val = shuffled[cfg.test_size : cfg.test_size + cfg.val_size]
    train = shuffled[cfg.test_size + cfg.val_size : needed]
    return Splits(train=train, val=val, test=test)


def schema_overlap(train: list[dict], test: list[dict]) -> float:
    """Fraction of test examples whose table schema also appears in the training split.

    The split is random, and the dataset reuses tables across questions, so this
    number is reported with the results to be upfront about how "new" the test data is.
    """
    if not test:
        return 0.0
    train_schemas = {row["context"] for row in train}
    return round(sum(row["context"] in train_schemas for row in test) / len(test), 4)


def to_prompt_completion(row: dict) -> dict:
    """Conversational prompt/completion format understood by TRL's SFTTrainer.

    With this format TRL computes the loss on the completion (the SQL) only.
    """
    return {
        "prompt": build_messages(row["context"], row["question"]),
        "completion": [{"role": "assistant", "content": row["answer"]}],
    }


def load_raw_rows(dataset_id: str) -> list[dict]:
    """Download the dataset from the Hugging Face Hub (imported lazily)."""
    from datasets import load_dataset

    dataset = load_dataset(dataset_id, split="train")
    return [dict(r) for r in dataset]


def prepare_splits(cfg: DataConfig) -> Splits:
    """Download the dataset and return the deterministic train / val / test splits."""
    return split_rows(load_raw_rows(cfg.dataset_id), cfg)
