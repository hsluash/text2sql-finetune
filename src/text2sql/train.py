"""QLoRA fine-tuning entry point.

Usage:
    python -m text2sql.train --config configs/train.yaml [--hub-model-id user/repo] [--resume]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from text2sql.config import load_config
from text2sql.data import prepare_splits, to_prompt_completion
from text2sql.hub import fetch_last_checkpoint
from text2sql.modeling import load_base_model, load_tokenizer
from text2sql.schedule import compute_warmup_steps
from text2sql.tracking import save_log_history

logger = logging.getLogger("text2sql.train")


def parse_args() -> argparse.Namespace:
    """Command-line options: config path, Hub repo id and resume flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--hub-model-id", default=None, help="Overrides training.hub_model_id.")
    parser.add_argument(
        "--resume", action="store_true", help="Resume from last-checkpoint on the Hub repo."
    )
    return parser.parse_args()


def main() -> None:
    """Fine-tune with QLoRA, back checkpoints up to the Hub and save the training log."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    tcfg = cfg.training
    hub_id = args.hub_model_id or tcfg.hub_model_id
    set_seed(tcfg.seed)

    if not hub_id:
        logger.warning(
            "No hub_model_id set: checkpoints stay on local disk and are LOST if the "
            "Colab runtime disconnects. Pass --hub-model-id user/repo to enable Hub backups."
        )

    splits = prepare_splits(cfg.data)
    logger.info(
        "Split sizes: train=%d val=%d test=%d",
        len(splits.train),
        len(splits.val),
        len(splits.test),
    )
    train_ds = Dataset.from_list([to_prompt_completion(r) for r in splits.train])
    val_ds = Dataset.from_list([to_prompt_completion(r) for r in splits.val])

    compute_dtype = torch.bfloat16 if tcfg.bf16 else torch.float16
    tokenizer = load_tokenizer(cfg.model.base_model_id)
    model = load_base_model(cfg.model.base_model_id, compute_dtype)

    peft_config = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        task_type="CAUSAL_LM",
    )

    warmup_steps = compute_warmup_steps(
        len(splits.train),
        tcfg.per_device_train_batch_size,
        tcfg.gradient_accumulation_steps,
        tcfg.num_train_epochs,
        tcfg.warmup_ratio,
    )
    logger.info("Warmup steps: %d", warmup_steps)

    sft_config = SFTConfig(
        output_dir=tcfg.output_dir,
        num_train_epochs=tcfg.num_train_epochs,
        per_device_train_batch_size=tcfg.per_device_train_batch_size,
        per_device_eval_batch_size=tcfg.per_device_eval_batch_size,
        gradient_accumulation_steps=tcfg.gradient_accumulation_steps,
        learning_rate=tcfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=tcfg.weight_decay,
        logging_steps=tcfg.logging_steps,
        eval_strategy="steps",
        eval_steps=tcfg.eval_steps,
        save_strategy="steps",
        save_steps=tcfg.save_steps,
        save_total_limit=2,
        fp16=tcfg.fp16,
        bf16=tcfg.bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=cfg.model.max_length,
        completion_only_loss=True,  # learn to write the SQL, not to repeat the prompt
        report_to=tcfg.report_to,
        seed=tcfg.seed,
        push_to_hub=bool(hub_id),
        hub_model_id=hub_id,
        hub_strategy="checkpoint",  # keeps a resumable `last-checkpoint/` folder on the Hub
        hub_private_repo=tcfg.hub_private,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    # Trainable LoRA weights must be float32: the fp16 gradient scaler cannot
    # unscale fp16/bf16 gradients ("not implemented for 'BFloat16'").
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    resume_path = None
    if args.resume:
        if not hub_id:
            raise SystemExit("--resume needs a Hub repo (set --hub-model-id).")
        resume_path = fetch_last_checkpoint(hub_id, tcfg.output_dir)
        logger.info("Resuming from: %s", resume_path or "scratch (no checkpoint found)")

    trainer.train(resume_from_checkpoint=resume_path)
    log_path = save_log_history(
        trainer.state.log_history, Path(cfg.evaluation.results_dir) / "training_log.json"
    )
    logger.info("Training log saved to %s (commit it with the results).", log_path)
    trainer.save_model(tcfg.output_dir)
    if hub_id:
        trainer.push_to_hub(commit_message="Final LoRA adapter")
        logger.info("Adapter pushed to https://huggingface.co/%s", hub_id)


if __name__ == "__main__":
    main()
