"""Merge base / fine-tuned metrics into a Markdown report (no ML dependencies)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METRIC_ROWS = [
    ("Exact match (normalised SQL)", "exact_match"),
    ("Valid SQL rate (runs on schema)", "valid_sql_rate"),
    ("Execution accuracy", "execution_accuracy"),
    ("Execution accuracy (non-empty gold results)", "execution_accuracy_nonempty_gold"),
]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_report(
    base: dict, finetuned: dict, base_preds: list[dict], ft_preds: list[dict], n_examples: int = 3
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
        lines.append(f"| {label} | {b:.1%} | {f:.1%} | {f - b:+.1%} |")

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
    report = build_report(
        json.loads((d / "base_metrics.json").read_text()),
        json.loads((d / "finetuned_metrics.json").read_text()),
        _read_jsonl(d / "base_predictions.jsonl"),
        _read_jsonl(d / "finetuned_predictions.jsonl"),
    )
    (d / "RESULTS.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
