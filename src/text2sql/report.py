"""Merge base / fine-tuned metrics into a Markdown report (no ML dependencies)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2sql.sql_eval import normalize_ignoring_quote_style
from text2sql.tracking import summarize_training

METRIC_ROWS = [
    ("Exact match (normalised SQL)", "exact_match"),
    ("Valid SQL rate (runs on schema)", "valid_sql_rate"),
    ("Execution accuracy", "execution_accuracy"),
    ("Execution accuracy (non-empty gold results)", "execution_accuracy_nonempty_gold"),
]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def quote_insensitive_exact_match(preds: list[dict]) -> float:
    """Exact match after treating "x" and 'x' as the same literal (computed from predictions)."""
    if not preds:
        return 0.0
    hits = sum(
        normalize_ignoring_quote_style(p["prediction"]) == normalize_ignoring_quote_style(p["gold"])
        for p in preds
    )
    return hits / len(preds)


def _pts(diff: float) -> str:
    """Format a change in rates as percentage points, e.g. +60.5 pts."""
    return f"{diff * 100:+.1f} pts"


def build_report(
    base: dict,
    finetuned: dict,
    base_preds: list[dict],
    ft_preds: list[dict],
    n_examples: int = 3,
    training: dict | None = None,
) -> str:
    lines = [
        "# Results: base vs fine-tuned",
        "",
        f"Base model: `{base['base_model']}`  |  Adapter: `{finetuned.get('adapter')}`",
        f"Held-out test examples: {base['n_examples']} "
        f"(scorable: {base['n_scorable']}, with non-empty gold result: "
        f"{base['n_scorable_nonempty_gold']})",
        "",
        "| Metric | Base | Fine-tuned | Change |",
        "|---|---|---|---|",
    ]
    for label, key in METRIC_ROWS:
        b, f = base[key], finetuned[key]
        lines.append(f"| {label} | {b:.1%} | {f:.1%} | {_pts(f - b)} |")
        if key == "exact_match":
            bq = quote_insensitive_exact_match(base_preds)
            fq = quote_insensitive_exact_match(ft_preds)
            lines.append(
                f"| Exact match, ignoring quote style | {bq:.1%} | {fq:.1%} | {_pts(fq - bq)} |"
            )

    if "schema_overlap_with_train" in base:
        lines += [
            "",
            f"Share of test examples whose table schema also appears in the training split: "
            f"{base['schema_overlap_with_train']:.1%} (random split; see README limitations).",
        ]
    if training and training.get("total_steps"):
        lines += ["", "## Training summary", ""]
        if training.get("train_runtime_minutes") is not None:
            lines.append(f"- Runtime: {training['train_runtime_minutes']} minutes")
        lines.append(f"- Optimizer steps: {training['total_steps']}")
        lines.append(
            f"- Train loss: {training['first_train_loss']} -> {training['last_train_loss']}"
        )
        lines.append(
            f"- Validation loss: {training['first_eval_loss']} -> {training['last_eval_loss']}"
        )

    improved = [
        (b, f)
        for b, f in zip(base_preds, ft_preds, strict=True)
        if f["exec_match"] and not b["exec_match"]
    ][:n_examples]
    if improved:
        lines += ["", "## Examples fixed by fine-tuning", ""]
        for b, f in improved:
            lines += [
                f"**Question:** {b['question']}",
                f"- Schema: `{b['context']}`",
                f"- Gold: `{b['gold']}`",
                f"- Base: `{b['prediction']}`",
                f"- Fine-tuned: `{f['prediction']}`",
                "",
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    d = Path(args.results_dir)
    log_path = d / "training_log.json"
    training = (
        summarize_training(json.loads(log_path.read_text(encoding="utf-8")))
        if log_path.exists()
        else None
    )
    report = build_report(
        json.loads((d / "base_metrics.json").read_text()),
        json.loads((d / "finetuned_metrics.json").read_text()),
        _read_jsonl(d / "base_predictions.jsonl"),
        _read_jsonl(d / "finetuned_predictions.jsonl"),
        training=training,
    )
    (d / "RESULTS.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
