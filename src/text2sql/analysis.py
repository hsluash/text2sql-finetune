"""Where does the gain come from, and what does the model still get wrong? (no GPU needed)

Works on the saved prediction files only:

* **Schema-style breakdown**: the test set mixes single-table WikiSQL-style questions with
  multi-table Spider-style ones. Reporting them separately shows what the gain rests on.
* **Unscorable gold queries**: a few dataset labels cannot run on SQLite at all (for example
  ``crowd > 22 OFFSET 449``, where "22,449" was split at the comma). They are excluded from the
  execution metrics but not from exact match, so this module counts them.
* **Failure categories**: a rule-based sort of the fine-tuned model's mistakes. The categories
  are heuristics meant to guide reading, not a ground-truth labelling.

Usage:
    python -m text2sql.analysis [--results-dir results]     # writes results/ERROR_ANALYSIS.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from text2sql.sql_eval import (
    _LITERAL_RE,
    _NUMBER_RE,
    normalize_ignoring_quote_style,
    normalize_sql,
    score_example,
)

STYLE_SINGLE = "WikiSQL-style (single table)"
STYLE_MULTI = "Spider-style (multi-table / named schemas)"

# WikiSQL tables are auto-named ``table_name_12`` or ``table_1973842_1``.
_WIKISQL_TABLE_RE = re.compile(r"\btable_(?:name_)?\d+(?:_\d+)*\b")
_AGG_RE = re.compile(r"\b(?:count|sum|avg|min|max)\s*\(([^()]*)\)", re.IGNORECASE)
_OPERATOR_RE = re.compile(r"<=|>=|<>|!=|=|<|>")

CAT_UNSCORABLE = "Gold query cannot run on SQLite"
CAT_INVALID = "Prediction is not valid SQL"
CAT_CASING = "Text literal differs only in letter case"
CAT_AGG = "Aggregation differs (COUNT/SUM/AVG/MIN/MAX added, dropped or swapped)"
CAT_LITERAL = "Literal value differs (text or number)"
CAT_OPERATOR = "Comparison operator differs"
CAT_JOIN = "Multi-table query differs (aliases, join order or grouping)"
CAT_OTHER = "Other structural difference"


def schema_style(context: str) -> str:
    """Single-table WikiSQL-style schema, or anything else (Spider-style)."""
    return STYLE_SINGLE if _WIKISQL_TABLE_RE.search(context) else STYLE_MULTI


def is_scorable(record: dict) -> bool:
    """True if the gold query runs on the synthetic schema (so execution metrics apply)."""
    return score_example(record["context"], record["gold"], record["prediction"]).scorable


def _exact(record: dict) -> bool:
    return normalize_sql(record["prediction"]) == normalize_sql(record["gold"])


def breakdown(base_preds: list[dict], ft_preds: list[dict]) -> list[dict]:
    """Execution matches per schema style. Unscorable examples count as misses, as in
    ``significance.py``, so these numbers are comparable with the paired test."""
    rows = []
    for style in (STYLE_SINGLE, STYLE_MULTI):
        idx = [i for i, r in enumerate(ft_preds) if schema_style(r["context"]) == style]
        rows.append(
            {
                "style": style,
                "n": len(idx),
                "base_correct": sum(bool(base_preds[i]["exec_match"]) for i in idx),
                "finetuned_correct": sum(bool(ft_preds[i]["exec_match"]) for i in idx),
            }
        )
    return rows


def unscorable_summary(preds: list[dict]) -> dict:
    """How many gold queries cannot run, and how many of those still count as exact matches."""
    bad = [r for r in preds if not is_scorable(r)]
    scorable = [r for r in preds if is_scorable(r)]
    return {
        "n_unscorable": len(bad),
        # The comma-split artefact: ``OFFSET`` without ``LIMIT`` is a syntax error in SQLite.
        "n_unscorable_offset_artefact": sum(
            bool(re.search(r"\boffset\b", r["gold"], re.I))
            and not re.search(r"\blimit\b", r["gold"], re.I)
            for r in bad
        ),
        "n_unscorable_exact_hits": sum(_exact(r) for r in bad),
        "exact_match_all": sum(_exact(r) for r in preds) / len(preds) if preds else 0.0,
        "exact_match_scorable": (sum(_exact(r) for r in scorable) / len(scorable))
        if scorable
        else 0.0,
    }


def _mask_literals(sql: str) -> str:
    return _NUMBER_RE.sub("?", _LITERAL_RE.sub("?", sql))


def classify_failure(record: dict) -> str:
    """Assign one heuristic category to a prediction that does not match the gold result."""
    score = score_example(record["context"], record["gold"], record["prediction"])
    if not score.scorable:
        return CAT_UNSCORABLE
    if not score.valid_sql:
        return CAT_INVALID
    gold = normalize_ignoring_quote_style(record["gold"])
    pred = normalize_ignoring_quote_style(record["prediction"])
    if gold.lower() == pred.lower():
        return CAT_CASING
    if _AGG_RE.sub(r"\1", gold) == _AGG_RE.sub(r"\1", pred):
        return CAT_AGG
    gold_masked, pred_masked = _mask_literals(gold), _mask_literals(pred)
    if gold_masked == pred_masked:
        return CAT_LITERAL
    if _OPERATOR_RE.sub("~", gold_masked) == _OPERATOR_RE.sub("~", pred_masked):
        return CAT_OPERATOR
    if " join " in f" {gold} ":
        return CAT_JOIN
    return CAT_OTHER


def categorize_failures(preds: list[dict]) -> dict[str, list[dict]]:
    """Group the examples whose execution result differs from gold by failure category."""
    groups: dict[str, list[dict]] = {}
    for record in preds:
        if not record["exec_match"]:
            groups.setdefault(classify_failure(record), []).append(record)
    return groups


def build_analysis_report(base_preds: list[dict], ft_preds: list[dict]) -> str:
    """Markdown report: schema-style breakdown, gold-label noise and failure categories."""
    lines = ["# Error analysis (fine-tuned model)", ""]

    lines += [
        "## Where the gain comes from",
        "",
        "Execution matches per schema style (unscorable examples count as misses).",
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
        "Style is inferred from the table names (WikiSQL auto-names its tables), so it is a "
        "heuristic. The multi-table subset is small, so it cannot support a claim either way.",
        "",
    ]

    summary = unscorable_summary(ft_preds)
    lines += [
        "## Gold queries that cannot run",
        "",
        f"{summary['n_unscorable']} of {len(ft_preds)} gold queries cannot run on SQLite, so they "
        "are left out of the execution metrics. "
        f"{summary['n_unscorable_offset_artefact']} of them are one dataset artefact: a question "
        'about a crowd of "22,449" has the gold `crowd > 22 OFFSET 449`, because the number was '
        "split at the comma. Exact match still counts these rows, and "
        f"{summary['n_unscorable_exact_hits']} of them are exact-match hits for the fine-tuned "
        "model, which simply reproduced the broken pattern.",
        "",
        f"Exact match over all {len(ft_preds)} examples: {summary['exact_match_all']:.1%}. "
        f"Exact match over the scorable examples only: {summary['exact_match_scorable']:.1%}.",
        "",
    ]

    groups = categorize_failures(ft_preds)
    total = sum(len(v) for v in groups.values())
    lines += [
        "## What the fine-tuned model still gets wrong",
        "",
        f"{total} of {len(ft_preds)} examples do not match the gold result. "
        "Categories are rule-based heuristics; each example is the first one in its group.",
        "",
        "| Category | Count |",
        "|---|---|",
    ]
    counts = Counter({k: len(v) for k, v in groups.items()})
    for category, count in counts.most_common():
        lines.append(f"| {category} | {count} |")
    lines.append("")
    for category, _ in counts.most_common():
        example = groups[category][0]
        lines += [
            f"**{category}**",
            f"- Question: {example['question']}",
            f"- Gold: `{example['gold']}`",
            f"- Prediction: `{example['prediction']}`",
            "",
        ]
    lines += [
        "Several aggregation and join failures are not clear model errors: the gold label is "
        'ambiguous (for example `AVG` for "how many losses"), and a join that swaps the '
        "T1/T2 aliases can be correct but still fail the synthetic-row comparison.",
        "",
    ]
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    d = Path(args.results_dir)
    report = build_analysis_report(
        _read_jsonl(d / "base_predictions.jsonl"), _read_jsonl(d / "finetuned_predictions.jsonl")
    )
    (d / "ERROR_ANALYSIS.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
