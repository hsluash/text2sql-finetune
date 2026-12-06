"""Evaluate a model (base or base + LoRA adapter) on the held-out test split.

Usage:
    python -m text2sql.evaluate --tag base
    python -m text2sql.evaluate --tag finetuned --adapter user/repo
    python -m text2sql.evaluate --tag fewshot --few-shot 3      # stronger baseline, no training
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from text2sql.config import load_config
from text2sql.data import prepare_splits, schema_overlap
from text2sql.prompts import build_messages, extract_sql
from text2sql.sql_eval import aggregate, score_example

logger = logging.getLogger("text2sql.evaluate")


def parse_args() -> argparse.Namespace:
    """Command-line options: config path, run tag (base / finetuned) and optional adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--tag", required=True, help="Label for the output files, e.g. base.")
    parser.add_argument("--adapter", default=None, help="LoRA adapter: Hub id or local path.")
    parser.add_argument(
        "--few-shot",
        type=int,
        default=0,
        metavar="K",
        help="Prepend K worked examples (the first K training rows) to every prompt.",
    )
    return parser.parse_args()


def generate(
    model,
    tokenizer,
    rows: list[dict],
    batch_size: int,
    max_new_tokens: int,
    examples: list[dict] | None = None,
) -> list[str]:
    """Greedy-decode one SQL query per row (greedy = deterministic, reproducible)."""
    import torch

    outputs: list[str] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                build_messages(r["context"], r["question"], examples),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            # Greedy decoding (do_sample=False): same model + same data -> same numbers.
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        # Drop the prompt tokens (left-padded, so all prompts end at the same position).
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        logger.info("Generated %d/%d", min(start + batch_size, len(rows)), len(rows))
    return outputs


def main() -> None:
    """Generate SQL for the held-out test set, score it and write metrics + predictions."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    cfg = load_config(args.config)

    import torch
    from peft import PeftModel

    from text2sql.modeling import load_base_model, load_tokenizer

    splits = prepare_splits(cfg.data)
    test_rows = splits.test
    tokenizer = load_tokenizer(cfg.model.base_model_id, padding_side="left")
    # Same compute dtype as training, so base and fine-tuned run like-for-like.
    compute_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16
    model = load_base_model(cfg.model.base_model_id, compute_dtype)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # Few-shot demonstrations come from the training split, never from the test set.
    examples = splits.train[: args.few_shot] if args.few_shot else None
    raw_outputs = generate(
        model,
        tokenizer,
        test_rows,
        cfg.evaluation.batch_size,
        cfg.evaluation.max_new_tokens,
        examples,
    )

    scores, records = [], []
    for row, raw in zip(test_rows, raw_outputs, strict=True):
        prediction = extract_sql(raw)
        score = score_example(row["context"], row["answer"], prediction)
        scores.append(score)
        records.append(
            {
                "question": row["question"],
                "context": row["context"],
                "gold": row["answer"],
                "prediction": prediction,
                "exact_match": score.exact_match,
                "exec_match": score.exec_match,
            }
        )

    metrics = aggregate(scores)
    metrics.update(
        {
            "tag": args.tag,
            "base_model": cfg.model.base_model_id,
            "adapter": args.adapter,
            "few_shot_k": args.few_shot,
            "schema_overlap_with_train": schema_overlap(splits.train, splits.test),
        }
    )

    out_dir = Path(cfg.evaluation.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / f"{args.tag}_predictions.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    logger.info("Metrics: %s", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
