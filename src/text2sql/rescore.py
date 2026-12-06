"""Re-score saved predictions with the current scorer (no GPU, no model needed).

Use it after any change to ``sql_eval.py``: generation is deterministic (greedy), so the saved
predictions stay valid and only the scoring has to be redone.

Usage:
    python -m text2sql.rescore [--results-dir results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2sql.sql_eval import aggregate, score_example

TAGS = ("base", "finetuned")
OPTIONAL_TAGS = ("fewshot",)  # only re-scored if the file exists


def rescore_records(records: list[dict]) -> tuple[list[dict], dict]:
    """Return updated prediction records and the aggregated metrics."""
    scores, updated = [], []
    for record in records:
        score = score_example(record["context"], record["gold"], record["prediction"])
        scores.append(score)
        updated.append({**record, "exact_match": score.exact_match, "exec_match": score.exec_match})
    return updated, aggregate(scores)


def rescore_tag(results_dir: Path, tag: str) -> dict:
    metrics_path = results_dir / f"{tag}_metrics.json"
    predictions_path = results_dir / f"{tag}_predictions.jsonl"
    old = json.loads(metrics_path.read_text(encoding="utf-8"))
    with open(predictions_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    updated, metrics = rescore_records(records)
    # Keep metadata that scoring does not produce (tag, model ids, schema overlap, ...).
    merged = {**metrics, **{k: v for k, v in old.items() if k not in metrics}}
    metrics_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    with open(predictions_path, "w", encoding="utf-8") as f:
        for record in updated:
            f.write(json.dumps(record) + "\n")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    optional = [t for t in OPTIONAL_TAGS if (results_dir / f"{t}_metrics.json").exists()]
    for tag in (*TAGS, *optional):
        merged = rescore_tag(results_dir, tag)
        print(
            f"{tag}: exact={merged['exact_match']:.1%} "
            f"exec={merged['execution_accuracy']:.1%} "
            f"exec(non-empty)={merged['execution_accuracy_nonempty_gold']:.1%}"
        )


if __name__ == "__main__":
    main()
