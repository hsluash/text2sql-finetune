"""Merge base / fine-tuned metrics into a Markdown report (no ML dependencies)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2sql.analysis import breakdown, unscorable_summary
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
    fewshot: dict | None = None,
    fewshot_preds: list[dict] | None = None,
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
    summary = unscorable_summary(ft_preds)
    if summary["n_unscorable"]:
        lines += [
            "",
            f"Exact match uses all {base['n_examples']} examples; the execution rows use the "
            f"{base['n_scorable']} scorable ones. {summary['n_unscorable']} gold queries cannot "
            f"run on SQLite (broken or ambiguous labels), and "
            f"{summary['n_unscorable_exact_hits']} of them count as exact-match hits for the "
            f"fine-tuned model. Exact match over the scorable examples only: "
            f"{summary['exact_match_scorable']:.1%}.",
        ]

    lines += [
        "",
        "## Where the gain comes from",
        "",
        "Execution matches by schema style (unscorable examples count as misses).",
        "",
        "| Schema style | Examples | Base correct | Fine-tuned correct |",
        "|---|---|---|---|",
    ]
    for row in breakdown(base_preds, ft_preds):
        lines.append(
            f"| {row['style']} | {row['n']} | {row['base_correct']} | {row['finetuned_correct']} |"
        )
    lines += [
        "",
        "The test set is dominated by single-table questions, and the multi-table subset is too "
        "small to show whether the gain carries over. See `ERROR_ANALYSIS.md`.",
    ]

    if fewshot and fewshot_preds:
        k = fewshot.get("few_shot_k", "?")
        fq = quote_insensitive_exact_match(fewshot_preds)
        bq = quote_insensitive_exact_match(base_preds)
        tq = quote_insensitive_exact_match(ft_preds)
        lines += [
            "",
            f"## Stronger baseline: base model with {k} worked examples in the prompt",
            "",
            f"| Metric | Base (zero-shot) | Base ({k}-shot) | Fine-tuned |",
            "|---|---|---|---|",
        ]
        for label, key in METRIC_ROWS:
            lines.append(
                f"| {label} | {base[key]:.1%} | {fewshot[key]:.1%} | {finetuned[key]:.1%} |"
            )
            if key == "exact_match":
                lines.append(
                    f"| Exact match, ignoring quote style | {bq:.1%} | {fq:.1%} | {tq:.1%} |"
                )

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
    fewshot_path = d / "fewshot_metrics.json"
    has_fewshot = fewshot_path.exists() and (d / "fewshot_predictions.jsonl").exists()
    report = build_report(
        json.loads((d / "base_metrics.json").read_text()),
        json.loads((d / "finetuned_metrics.json").read_text()),
        _read_jsonl(d / "base_predictions.jsonl"),
        _read_jsonl(d / "finetuned_predictions.jsonl"),
        training=training,
        fewshot=json.loads(fewshot_path.read_text()) if has_fewshot else None,
        fewshot_preds=_read_jsonl(d / "fewshot_predictions.jsonl") if has_fewshot else None,
    )
    (d / "RESULTS.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
