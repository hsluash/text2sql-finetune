# text2sql-finetune

Fine-tune a 1.5B-parameter open model (**Qwen2.5-1.5B-Instruct**) to turn a natural-language
question plus a database schema into a **SQLite query**, and *prove* the improvement with a
before/after evaluation that actually executes the generated SQL.

> **Assignment objective:** fine-tune a model with at least 1B parameters on an openly
> available Hugging Face dataset, and clearly show the objective is achieved.
> **Our objective:** raise text-to-SQL quality (exact match and execution accuracy) on a
> held-out test set, compared with the untouched base model.

## Results

> Fill this table from `results/RESULTS.md` after running the pipeline (step 4 below).
> Numbers are produced by `make report`; none are hand-written. The loss curve data is in
> `results/training_log.json`.

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Exact match (normalised SQL) | _tbd_ | _tbd_ | _tbd_ |
| Valid SQL rate | _tbd_ | _tbd_ | _tbd_ |
| Execution accuracy | _tbd_ | _tbd_ | _tbd_ |
| Execution accuracy (non-empty gold results) | _tbd_ | _tbd_ | _tbd_ |

Adapter on the Hub: `https://huggingface.co/<your-username>/qwen2.5-1.5b-text2sql-lora`

---

## Quick start

### 1. Verify the logic locally (no GPU, ~1 second)
```bash
python -m venv .venv && source .venv/bin/activate
make install-dev      # pydantic, pyyaml, pytest, ruff only
make lint test
```

### 2. Run everything on Google Colab (free T4)
Open `notebooks/colab_run.ipynb` in Colab, select a **T4 GPU**, add a Colab secret `HF_TOKEN`
(Hugging Face token with *write* access), and run the cells in order. The notebook is a thin
wrapper that calls the same scripts listed below, so Colab and a local GPU box behave identically.

### 3. Or run the commands yourself (any CUDA GPU machine)
```bash
make install                                   # adds torch-side libs: transformers, peft, trl, bitsandbytes...
export HF_TOKEN=hf_xxx                         # needs write access
make baseline                                  # evaluate the base model  -> results/base_*.{json,jsonl}
python -m text2sql.train --config configs/train.yaml --hub-model-id <user>/<repo>
make finetuned ADAPTER=<user>/<repo>           # evaluate the adapter     -> results/finetuned_*.{json,jsonl}
make report                                    # results/RESULTS.md
```
If Colab disconnects mid-training: reinstall, then run the same train command with `--resume`.
Training continues from the checkpoint stored on the Hub.

### 4. Expected runtime (estimate, not measured)
Training 5,000 examples for 2 epochs with QLoRA on a free T4 should take roughly one to a few
hours; each evaluation run (200 examples) a few minutes. Reduce `train_size` or
`num_train_epochs` in `configs/train.yaml` if you need it faster.

---

## How it works

```
b-mc2/sql-create-context ──► dedupe ─► seeded shuffle ─► test(200) | val(200) | train(5000)
                                                          │
 base model (4-bit) ──► evaluate ──► results/base_*       │
        │                                                 ▼
        └──► QLoRA fine-tune on train (loss on SQL only) ──► adapter on HF Hub
                                                          │
 base model + adapter (4-bit) ──► evaluate ──► results/finetuned_* ──► RESULTS.md
```

Evaluation generates one query per test example with greedy decoding, extracts the SQL, then
scores it (exact match, validity, execution match) using Python's built-in `sqlite3`.

## Project layout
```
configs/train.yaml        every experiment setting (data, model, LoRA, training, eval)
src/text2sql/
  config.py               typed, validated YAML config (pydantic)
  prompts.py              the single prompt format + SQL extraction from raw output
  data.py                 load, dedupe, deterministic split, TRL formatting
  modeling.py             4-bit model + tokenizer loading (shared by train/eval)
  train.py                QLoRA fine-tuning with Hub checkpointing / resume
  schedule.py             converts the warmup ratio into optimizer steps
  evaluate.py             generate + score on the held-out test set
  sql_eval.py             SQLite-based metrics (no ML deps, fully unit-tested)
  report.py               base vs fine-tuned Markdown report
  tracking.py             saves the training log (loss curve data) as JSON
  hub.py                  download the last checkpoint from the Hub for resuming
tests/                    pytest suite for everything that does not need a GPU
notebooks/colab_run.ipynb thin Colab runner
Makefile                  one command per step
```

---

## Why these choices (design decisions)

Each decision below states the alternative we considered and why we picked this one.

### Model: `Qwen/Qwen2.5-1.5B-Instruct`
- **Meets the requirement** (1.5B parameters > 1B minimum).
- **Fits free hardware.** In 4-bit it needs a few GB of VRAM, well within a Colab T4's 16 GB.
- **Permissive license** (Apache 2.0), so there is no gated-access step for reviewers.
- **Instruction-tuned base** already follows chat formatting and knows some SQL, which makes the
  *before* number meaningful (a real baseline, not zero) and makes small data enough to improve it.
- *Alternatives:* Llama-3.2-1B (gated, needs license acceptance); bigger 7B models (do not
  train comfortably on a free T4 in the time available).

### Dataset: `b-mc2/sql-create-context`
- **Openly available on the Hugging Face Hub**, CC-BY-4.0 licensed, about 78.6k examples built
  from WikiSQL and Spider.
- **Each example is `(question, CREATE TABLE schema, SQL answer)`.** Giving the schema in the
  prompt is the standard way to stop a model from hallucinating table and column names, and
  it lets us rebuild the schema in SQLite for execution-based evaluation.
- **It is a single `train` split**, so we make our own splits (below).
- *Attribution:* derived from WikiSQL and Spider; please see the dataset card for citations.

### Data size: 5,000 train / 200 validation / 200 test
- A 1.5B model adapts to a narrow, well-defined task from a few thousand examples, and 5k keeps
  training within a free-Colab session. This is configurable (`data.train_size`).
- **Seeded shuffle, disjoint slices, exact-duplicate removal.** Test data can never leak into
  training, and anyone re-running gets the identical split.
- **Validation** is used only to watch training loss; **test** is touched only by evaluation.

### Method: QLoRA (4-bit base + LoRA adapters) via `peft` + `trl`
- **Memory:** the frozen base model is quantised to 4-bit NF4 and only small LoRA matrices
  (rank 16) are trained. That is what makes a 1.5B model trainable on a free T4.
- **Output is a tiny adapter** (tens of MB) rather than a full model copy. It is fast to
  upload, easy to share with a reviewer, and loadable on top of the public base model.
- **`peft` and `trl` are the standard Hugging Face libraries** for this, so reviewers will
  recognise the code and it is maintained by the community.
- **LoRA on all attention and MLP projections** (`q,k,v,o,gate,up,down`) gives better quality
  than attention-only at a small cost in extra parameters.
- **Hyperparameters** (lr 2e-4, effective batch 16, cosine schedule, 2 epochs) are the
  widely used QLoRA defaults. We deliberately did not tune them: a clear, reproducible
  baseline is worth more here than squeezing out the last point.

### Loss on the SQL only (`completion_only_loss`)
Data is formatted as `prompt` (system + schema + question) and `completion` (the SQL). TRL
then computes the loss on the completion only. The model is rewarded for writing correct SQL,
not for memorising the schema text it is given.

### One prompt for training, base evaluation, and fine-tuned evaluation
`prompts.py` is the single source of truth. Using an identical prompt and identical
greedy decoding for both evaluations means any improvement comes from the weights alone.

### Evaluation: four metrics, with the limits stated
| Metric | What it tells you |
|---|---|
| Exact match | Strictest check (after lower-casing and whitespace normalisation, string literals preserved). It under-counts correct queries written differently. |
| Valid SQL rate | Does the query run on the schema without error? Catches hallucinated tables/columns and malformed SQL. |
| Execution accuracy | Gold and predicted queries run on the same database; results are compared. Rewards equivalent queries that exact match would reject. |
| Execution accuracy (non-empty gold) | Same, but only where the gold query returns rows, which removes trivial "both empty" matches. |

**Important limitation, stated honestly:** the dataset contains schemas but *no table rows*.
Running queries on empty tables would make everything match, so `sql_eval.py` fills an
in-memory SQLite database with small deterministic synthetic rows, seeded with the values that
appear in the gold query. This is a good proxy but not identical to running on the original
databases. A wrong query can occasionally still match by coincidence, and execution accuracy
is best read together with exact match and the non-empty-gold variant.
Queries run read-only (`PRAGMA query_only`), only `SELECT`/`WITH` statements are executed,
and each has a 2-second timeout.

### Base and fine-tuned models are both evaluated in 4-bit
This is the same numerical setup used during training, so the comparison is like-for-like.

### Greedy decoding
Deterministic output: the same model on the same data always gives the same numbers.

### Hugging Face Hub for checkpoints (instead of Google Drive)
- Free Colab sessions can disconnect at any time. With `hub_strategy="checkpoint"` the
  trainer pushes a resumable `last-checkpoint/` to the Hub as training runs.
- **Versioned and shareable:** a reviewer can load the adapter with one line, no Drive mounting.
- **Works outside Colab** with no extra setup.
- Trade-off: needs a write-scoped token. It is read from the `HF_TOKEN` environment variable
  (Colab secret) and is never written to the repo.

### Configuration: one validated YAML file
All settings live in `configs/train.yaml` and are parsed by pydantic with `extra="forbid"`,
so a typo fails immediately with a clear error instead of being silently ignored.
Experiments are reproduced by version-controlling the config, not by editing code.

### Code structure
- **`src/` layout with `pyproject.toml`**: the standard modern Python packaging, installable
  with `pip install -e .`, and avoids accidental imports from the working directory.
- **Heavy dependencies are optional extras (`[train]`), imported lazily.** The metric, data,
  config and report code needs no GPU libraries, so it is unit-tested in about a second
  anywhere, including in CI.
- **`torch` is not pinned**: Colab ships a CUDA build that matches its drivers, and
  reinstalling it is slow and a common source of breakage.
- **Standard-library `logging`** rather than an extra logging dependency.
- **`ruff`** for linting/formatting and **`pytest`** for tests, the common defaults.
- **A Makefile** gives one memorable command per step.
- **Lightweight experiment tracking, no external service.** See the next section.

### Experiment tracking
- **Settings:** `configs/train.yaml` is version-controlled, so git history records every setting.
- **Loss curves:** TensorBoard logging is on by default (`training.report_to`). The logs are
  pushed to the Hub with the checkpoints, so the model page can show a "Training metrics" tab.
  Locally run `tensorboard --logdir outputs/`.
- **Committed record:** after training, `results/training_log.json` holds the train and
  validation loss per logged step, so the curve is reviewable straight from the repository.
- **Outcome metrics:** `results/*_metrics.json`, `*_predictions.jsonl` and `RESULTS.md`.
- **Why not MLflow or W&B?** They add an account or a server to set up. For a single,
  reproducible run, config-in-git plus committed logs and results gives the same audit trail
  with no extra moving parts. If we ran many experiments, we would add one.

### Tests
`make test` covers the data split (sizes, disjointness, determinism), de-duplication,
prompt formatting, SQL extraction from messy model output, config validation, every metric
(including wrong, invalid and unscorable queries), and the report builder. GPU code
(`train.py`, `evaluate.py`, `modeling.py`) is exercised by running the pipeline, not unit tests.

---

## Known limitations
- Execution accuracy uses synthetic rows (see above), so it approximates execution on real data.
- The dataset targets simple-to-moderate single-database queries (WikiSQL and Spider derived);
  the model is not evaluated on very large schemas or on other SQL dialects.
- Single training run with a fixed seed. Differences of about one point should not be
  over-interpreted on a 200-example test set.
- Library APIs (notably `trl` and `transformers`) change between releases; for example
  `warmup_ratio` was removed, so warmup steps are computed in `schedule.py`. The code was
  checked against transformers 5.26 and trl 1.19. `pyproject.toml` sets minimum versions;
  if a newer release breaks a keyword argument, pin the previous version.

## AI assistance disclosure
Parts of this repository were written with the help of an AI assistant (Claude) and then
reviewed, run, and adapted by the author.
