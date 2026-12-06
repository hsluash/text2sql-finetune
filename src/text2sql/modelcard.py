"""Generate (and optionally upload) a model card for the LoRA adapter.

Usage:
    python -m text2sql.modelcard --hub-id user/repo            # writes results/MODEL_CARD.md
    python -m text2sql.modelcard --hub-id user/repo --push     # also uploads it as README.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2sql.analysis import STYLE_MULTI, breakdown
from text2sql.report import quote_insensitive_exact_match

METRIC_ROWS = (
    ("Exact match (normalised SQL)", "exact_match"),
    ("Valid SQL rate", "valid_sql_rate"),
    ("Execution accuracy", "execution_accuracy"),
    ("Execution accuracy (non-empty gold results)", "execution_accuracy_nonempty_gold"),
)


def build_model_card(
    hub_id: str,
    base_model: str,
    dataset_id: str,
    base: dict,
    finetuned: dict,
    training: dict | None = None,
    base_preds: list[dict] | None = None,
    ft_preds: list[dict] | None = None,
    significance: dict | None = None,
) -> str:
    table_rows = []
    for label, key in METRIC_ROWS:
        table_rows.append(f"| {label} | {base[key]:.1%} | {finetuned[key]:.1%} |")
        if key == "exact_match" and base_preds and ft_preds:
            bq = quote_insensitive_exact_match(base_preds)
            fq = quote_insensitive_exact_match(ft_preds)
            table_rows.append(f"| Exact match, ignoring quote style | {bq:.1%} | {fq:.1%} |")
    rows = "\n".join(table_rows)

    paired = ""
    if significance:
        paired = (
            f"\nPaired comparison on the same {significance['n_examples']} questions: "
            f"{significance['fixed_by_finetuning']} queries fixed, "
            f"{significance['broken_by_finetuning']} broken; execution accuracy "
            f"{significance['accuracy_change_pts']:+.1f} points "
            f"(95% bootstrap CI {significance['ci95_low_pts']:+.1f} to "
            f"{significance['ci95_high_pts']:+.1f}). Unscorable queries count as misses here.\n"
        )

    overlap = base.get("schema_overlap_with_train")
    overlap_line = (
        f"- Only {overlap:.1%} of test examples share a table schema with the training split, "
        "but the split is random, so questions about similar tables are still alike. A split "
        "grouped by source dataset or schema would be a stricter test."
        if overlap is not None
        else "- The split is random, so test questions can resemble training questions."
    )
    composition_line = (
        "- The test set is almost entirely single-table WikiSQL-style questions, so the results "
        "say little about multi-table schemas."
    )
    if ft_preds and base_preds:
        multi = next(r for r in breakdown(base_preds, ft_preds) if r["style"] == STYLE_MULTI)
        if multi["n"]:
            composition_line = (
                f"- Only {multi['n']} of {len(ft_preds)} test examples are multi-table "
                f"(Spider-style); on those the adapter got {multi['finetuned_correct']} right "
                f"against {multi['base_correct']} for the base model, so the gain is shown for "
                "single-table questions only."
            )
    runtime = ""
    if training and training.get("train_runtime_minutes") is not None:
        runtime = f"\nTraining took about {training['train_runtime_minutes']} minutes.\n"
    return f"""---
base_model: {base_model}
library_name: peft
license: apache-2.0
datasets:
- {dataset_id}
language:
- en
pipeline_tag: text-generation
tags:
- text-to-sql
- sql
- lora
- qlora
---

# {hub_id.split("/")[-1]}

LoRA adapter for [`{base_model}`](https://huggingface.co/{base_model}) that turns a table
schema (`CREATE TABLE ...`) and a question into a single SQLite query. Trained with QLoRA on
[`{dataset_id}`](https://huggingface.co/datasets/{dataset_id}) (CC-BY-4.0, derived from
WikiSQL and Spider).

## Results (held-out test set, {base["n_examples"]} examples)

| Metric | Base model | This adapter |
|---|---|---|
{rows}
{paired}
Execution accuracy runs the gold and predicted queries on an in-memory SQLite database built
from the schema and filled with synthetic rows (the dataset has no table data), so it is an
approximation of execution on real data.
{runtime}
## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{base_model}")
model = AutoModelForCausalLM.from_pretrained(
    "{base_model}", torch_dtype=torch.float16, device_map="auto"
)
model = PeftModel.from_pretrained(model, "{hub_id}")

messages = [
    {{"role": "system", "content": "You are a text-to-SQL assistant. Given a database schema "
     "and a question, reply with a single SQLite query and nothing else."}},
    {{"role": "user", "content": "Schema:\\nCREATE TABLE head (name VARCHAR, age INTEGER)\\n\\n"
     "Question: How many heads are older than 56?"}},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations

- Trained for single-database, simple-to-moderate queries (SQLite dialect); not evaluated on
  other dialects or very large schemas.
- Single training run with a fixed seed, evaluated on a small test set.
{composition_line}
{overlap_line}
- Execution accuracy uses synthetic rows, and a few dataset gold queries cannot run on SQLite
  at all; see `results/ERROR_ANALYSIS.md` in the code repository.
"""


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    from text2sql.config import load_config
    from text2sql.tracking import summarize_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--hub-id", required=True)
    parser.add_argument("--push", action="store_true", help="Upload as README.md to the Hub repo.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    d = Path(args.results_dir)
    log_path = d / "training_log.json"
    training = summarize_training(_read(log_path)) if log_path.exists() else None
    card = build_model_card(
        args.hub_id,
        cfg.model.base_model_id,
        cfg.data.dataset_id,
        _read(d / "base_metrics.json"),
        _read(d / "finetuned_metrics.json"),
        training,
        base_preds=_read_jsonl(d / "base_predictions.jsonl"),
        ft_preds=_read_jsonl(d / "finetuned_predictions.jsonl"),
        significance=_read(d / "significance.json") if (d / "significance.json").exists() else None,
    )
    out = d / "MODEL_CARD.md"
    out.write_text(card, encoding="utf-8")
    print(f"Wrote {out}")

    if args.push:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(out),
            path_in_repo="README.md",
            repo_id=args.hub_id,
            commit_message="Add model card",
        )
        print(f"Uploaded model card to https://huggingface.co/{args.hub_id}")


if __name__ == "__main__":
    main()
