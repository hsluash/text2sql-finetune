---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
license: apache-2.0
datasets:
- b-mc2/sql-create-context
language:
- en
pipeline_tag: text-generation
tags:
- text-to-sql
- sql
- lora
- qlora
---

# qwen2.5-1.5b-text2sql-lora

LoRA adapter for [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) that turns a table
schema (`CREATE TABLE ...`) and a question into a single SQLite query. Trained with QLoRA on
[`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (CC-BY-4.0, derived from
WikiSQL and Spider).

## Results (held-out test set, 200 examples)

| Metric | Base model | This adapter |
|---|---|---|
| Exact match (normalised SQL) | 15.0% | 75.5% |
| Exact match, ignoring quote style | 45.0% | 76.0% |
| Valid SQL rate | 97.5% | 99.0% |
| Execution accuracy | 61.7% | 88.3% |
| Execution accuracy (non-empty gold results) | 57.1% | 87.6% |

Paired comparison on the same 200 questions: 54 queries fixed, 2 broken; execution accuracy +26.0 points (95% bootstrap CI +20.0 to +32.5). Unscorable queries count as misses here.

Execution accuracy runs the gold and predicted queries on an in-memory SQLite database built
from the schema and filled with synthetic rows (the dataset has no table data), so it is an
approximation of execution on real data.

Training took about 28.7 minutes.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float16, device_map="auto"
)
model = PeftModel.from_pretrained(model, "Aishwaya47/qwen2.5-1.5b-text2sql-lora")

messages = [
    {"role": "system", "content": "You are a text-to-SQL assistant. Given a database schema "
     "and a question, reply with a single SQLite query and nothing else."},
    {"role": "user", "content": "Schema:\nCREATE TABLE head (name VARCHAR, age INTEGER)\n\n"
     "Question: How many heads are older than 56?"},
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
- Only 14 of 200 test examples are multi-table (Spider-style); on those the adapter got 10 right against 10 for the base model, so the gain is shown for single-table questions only.
- Only 1.0% of test examples share a table schema with the training split, but the split is random, so questions about similar tables are still alike. A split grouped by source dataset or schema would be a stricter test.
- Execution accuracy uses synthetic rows, and a few dataset gold queries cannot run on SQLite
  at all; see `results/ERROR_ANALYSIS.md` in the code repository.
