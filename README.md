# text2sql-finetune

[![CI](https://github.com/hsluash/text2sql-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/hsluash/text2sql-finetune/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Model](https://img.shields.io/badge/model-Qwen2.5--1.5B%20%2B%20LoRA-orange)

Fine-tune a 1.5B-parameter open model (**Qwen2.5-1.5B-Instruct**) to turn a natural-language
question plus a database schema into a **SQLite query**, and *prove* the improvement with a
before/after evaluation that actually executes the generated SQL.

> **Assignment objective:** fine-tune a model with at least 1B parameters on an openly
> available Hugging Face dataset, and clearly show the objective is achieved.
> **Our objective:** raise text-to-SQL quality (exact match and execution accuracy) on a
> held-out test set, compared with the untouched base model.

**Contents:** [Results](#results) · [Training summary](#training-summary) · [Quick start](#quick-start) ·
[How it works](#how-it-works) · [Project layout](#project-layout) ·
[Design decisions](#why-these-choices-design-decisions) · [Limitations](#known-limitations)

## Results

**Objective met:** on 196 scorable held-out queries, execution accuracy rises from **61.7% to 88.3%**
(+26.5 points) after fine-tuning a 1.5B-parameter model on an open Hugging Face dataset, and the
gain is statistically significant (see below).

> Numbers come from `results/RESULTS.md`, which `make report` generates from the saved metrics
> and predictions. The loss curve data is in `results/training_log.json`.

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Exact match (normalised SQL) | 15.0% | 75.5% | +60.5 pts |
| Exact match, ignoring quote style | 45.0% | 76.0% | +31.0 pts |
| Valid SQL rate (runs on schema) | 97.5% | 99.0% | +1.5 pts |
| Execution accuracy | 61.7% | 88.3% | +26.5 pts |
| Execution accuracy (non-empty gold results) | 57.1% | 87.6% | +30.6 pts |

Share of test examples whose table schema also appears in the training split: 1.0% (random split).

![Base vs fine-tuned metrics](results/results_comparison.png)

### Is the gain real or noise?
Both models answer the same 200 test questions, so they can be compared pair by pair
(`make significance`, no GPU needed; details in `results/significance.json`):

| | |
|---|---|
| Queries the fine-tuned model fixed / broke | **54 fixed, 2 broken** |
| McNemar exact test (paired) | p ≈ 4e-14 |
| Change in execution accuracy, 95% bootstrap CI | +26.0 points (+20.0 to +32.5) |

Here every test example counts and an unscorable query is a miss, so these accuracies (60.5% to
86.5%) are slightly lower than the headline numbers, which exclude the 4 unscorable examples.

### Does prompting alone close the gap?
A fair objection is that the zero-shot baseline is weak. The base model was also evaluated with
3 worked examples in the prompt (`make fewshot K=3`; the examples are the first 3 training rows,
not chosen per question), on the same 200 test questions:

| Metric | Base (zero-shot) | Base (3-shot) | Fine-tuned |
|---|---|---|---|
| Exact match (normalised SQL) | 15.0% | 41.0% | 75.5% |
| Exact match, ignoring quote style | 45.0% | 43.0% | 76.0% |
| Execution accuracy | 61.7% | 57.1% | 88.3% |

Three examples teach the dataset's quote style (exact match rises from 15.0% to 41.0%) but do not
improve execution accuracy, which stays close to zero-shot (57.1% vs 61.7%) and about 31 points
below the fine-tuned model. This says that three fixed examples do not close the gap; it does not
show that no prompt could. Retrieving examples that match each question, or using more of them,
was not tried.

### How to read these results
- **Execution accuracy is the most meaningful number:** 61.7% to 88.3% on 196 scorable test
  queries (4 of the 200 gold queries cannot be run on their synthetic schema and are excluded).
  Of those 196, 170 return rows, so most matches are not trivial "both empty" results.
- **Strict exact match overstates the gain.** The dataset writes text values in double quotes,
  while the base model mostly writes single quotes. Ignoring quote style, the base model's exact
  match is 45.0% instead of 15.0%. So about 30 of the 60 points are the model learning the dataset's
  formatting convention, and the remaining roughly 31 points are queries that became correct.
- **The base model rarely wrote broken SQL** (97.5% valid). The improvement is mainly in writing
  the *right* query: correct columns, conditions and aggregation, in the dataset's style.
- **Much of the base model's error is letter case.** 34 of its 79 execution misses are text
  values with different capitalisation than the gold (`"new york 4"` instead of `"New York 4"`),
  against 3 of 27 for the fine-tuned model. SQLite compares text case-sensitively, so these would
  return nothing on real data. In effect the fine-tune learned three things: the dataset's quote
  style, to copy values from the question with their exact casing, and to write the minimal query
  without extras such as `DISTINCT` or `LIMIT`. `results/ERROR_ANALYSIS.md` has the per-model
  breakdown (`make analysis`).
- **The gain is shown on single-table questions.** 186 of the 200 test examples are WikiSQL-style
  single-table questions, where the model fixed 52 more queries than the base (111 to 163 correct).
  The remaining 14 are Spider-style multi-table questions, where both models got 10 right. That
  subset is too small to conclude anything, so the README does not claim the gain carries over to
  multi-table schemas (see `results/ERROR_ANALYSIS.md`).
- **4 of the 200 gold queries cannot run on SQLite**, and 3 of them are one dataset artefact:
  a question about a crowd of "22,449" has the gold `crowd > 22 OFFSET 449`, because the number was
  split at the comma. They are excluded from the execution metrics. Exact match still counts them
  (2 are hits for the fine-tuned model, which copied the broken pattern), so exact match uses 200
  examples and the execution rows use 196. Over the 196 scorable examples, exact match is 76.0%.
- **Caveats:** one training run, 200 test examples (sampling noise is roughly +/-3-4 points), and
  execution runs on synthetic rows rather than the original databases. A 26-point change is well
  outside that noise; differences of a few points are not meaningful.

## Training summary

- Runtime: 28.7 minutes
- Optimizer steps: 626
- Train loss: 0.1527 -> 0.0181
- Validation loss: 0.0538 -> 0.0311

Adapter on the Hub: `https://huggingface.co/Aishwaya47/qwen2.5-1.5b-text2sql-lora`

Training and validation loss (`make plot`, from `results/training_log.json`):

![Training and validation loss](results/loss_curve.png)

`results/RESULTS.md` also records the measured training runtime, the loss values, and the
share of test examples whose table schema also appears in the training split.

---

## Quick start

### 1. Verify the logic locally (no GPU, ~1 second)
```bash
python -m venv .venv && source .venv/bin/activate
make install-dev      # pydantic, pyyaml, matplotlib, pytest, ruff only (no GPU libraries)
make lint test
```
CI runs Python 3.10 and 3.12; this step was also checked on 3.13 (71 tests pass).

**Re-create the reported numbers without a GPU or any network access.** The saved predictions are
committed, so these commands rebuild the tables above from them (they overwrite files in `results/`,
so run `git status` afterwards to see what changed; only the PNG re-renders differ):
```bash
make rescore report significance analysis plot
```

### 2. Run everything on Google Colab (free T4)
Open `notebooks/colab_run.ipynb` in Colab, select a **T4 GPU**, add a Colab secret `HF_TOKEN`
(Hugging Face token with *write* access), **change `HUB_ID` in the authentication cell to your own
`<user>/<repo>`** (it is set to the author's repo, which you cannot push to), and run the cells in order. The notebook is a thin
wrapper that calls the same scripts listed below, so Colab and a local GPU box behave identically.

### 3. Or run the commands yourself (any CUDA GPU machine)
**Requirements.** A CUDA GPU (a 16 GB T4 is enough; see "Method" below), internet access to
huggingface.co, and a Hugging Face account. `HF_TOKEN` needs *write* access only for `make train`
and `make modelcard PUSH=1`; evaluating public models should not need one. Training takes about
29 minutes on a T4.

**Fastest check, no training:** the adapter used for the reported numbers is public, so you can
evaluate it directly (`make baseline` and then `make finetuned ADAPTER=Aishwaya47/qwen2.5-1.5b-text2sql-lora`).
Use your own `<user>/<repo>` for `HUB=` when you train, because you cannot push to someone else's repo.

**Library versions.** `pyproject.toml` only sets minimum versions, so `make install` takes the latest
releases. If something breaks, install the versions recorded for the reported run
(`results/environment.txt`) on top of it:
```bash
pip install transformers==5.24.0 trl==1.19.0 peft==0.22.0 bitsandbytes==0.50.2 \
  accelerate==1.16.0 datasets==4.8.5 huggingface_hub==1.33.0 tensorboard==2.21.0
```
(`torch` is not pinned on purpose: use the CUDA build that matches your driver.)

```bash
make install                                   # adds torch-side libs: transformers, peft, trl, bitsandbytes...
export HF_TOKEN=hf_xxx                         # needs write access (train / modelcard PUSH=1 only)
make env                                       # versions + GPU       -> results/environment.txt
make baseline                                  # evaluate the base model -> results/base_*.{json,jsonl}
make fewshot K=3                               # optional stronger baseline: base model + 3 worked examples
make train HUB=<user>/<repo>                   # QLoRA fine-tune; add RESUME=1 to continue
make finetuned ADAPTER=<user>/<repo>           # evaluate the adapter -> results/finetuned_*.{json,jsonl}
make rescore                                   # re-score saved predictions after a scorer change (no GPU)
make report                                    # results/RESULTS.md
make significance                              # paired significance test -> results/significance.json
make analysis                                  # schema-style breakdown + failure categories -> results/ERROR_ANALYSIS.md
make plot                                      # results/loss_curve.png and results/results_comparison.png
make modelcard HUB=<user>/<repo> PUSH=1        # model card -> results/MODEL_CARD.md and the Hub repo
```
If Colab disconnects mid-training: reinstall, then run the same train command with `RESUME=1`
(`--resume`). Training continues from the checkpoint stored on the Hub.

Colab's disk is temporary: download `results/` (last notebook cell) and commit it to the repo.

### 4. Runtime
Training time and loss values are measured and written to `results/RESULTS.md` (section
"Training summary") from the Trainer log, so nothing here is guessed. To make a run faster,
reduce `train_size` or `num_train_epochs` in `configs/train.yaml`.

---

## How it works

```mermaid
flowchart TD
    D["b-mc2/sql-create-context<br/>78.6k examples"] --> P["dedupe, seeded shuffle"]
    P --> TR["train 5,000"]
    P --> VA["validation 200"]
    P --> TE["test 200"]
    BASE["Qwen2.5-1.5B-Instruct<br/>(4-bit)"] --> EB["evaluate base<br/>results/base_*"]
    TE --> EB
    TR --> FT["QLoRA fine-tune<br/>loss on the SQL only"]
    VA --> FT
    BASE --> FT
    FT --> AD["LoRA adapter<br/>on the HF Hub"]
    AD --> EF["evaluate base + adapter<br/>results/finetuned_*"]
    TE --> EF
    EB --> R["RESULTS.md, charts,<br/>significance test"]
    EF --> R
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
  significance.py         paired significance test of the gain (McNemar + bootstrap CI)
  analysis.py             schema-style breakdown, unrunnable gold queries, failure categories per model
  rescore.py              re-scores saved predictions with the current scorer (no GPU)
  tracking.py             saves the training log (loss curve data) as JSON and summarises it
  plot.py                 loss / learning-rate curves and the base-vs-fine-tuned bar chart
  envinfo.py              records library + GPU versions for reproducibility
  modelcard.py            builds (and optionally uploads) the Hub model card
  hub.py                  download the last checkpoint from the Hub for resuming
tests/                    pytest suite for everything that does not need a GPU
notebooks/colab_run.ipynb thin Colab runner
Makefile                  one command per step
.github/workflows/ci.yml  lint, format check and tests on every push / pull request
LICENSE                   MIT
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

### fp16 on a T4 and float32 adapter weights
A free Colab T4 has no bfloat16 support, so training uses fp16 mixed precision. Recent TRL
versions store the QLoRA adapter weights in bfloat16, which the fp16 gradient scaler cannot
handle (`_amp_foreach_non_finite_check_and_unscale_cuda not implemented for BFloat16`).
`train.py` therefore upcasts the small trainable adapter to float32 when `fp16: true`. On an
A100/L4 use `bf16: true, fp16: false` and this step is skipped.

### Loss on the SQL only (`completion_only_loss`)
Data is formatted as `prompt` (system + schema + question) and `completion` (the SQL). TRL
then computes the loss on the completion only. The model is rewarded for writing correct SQL,
not for memorising the schema text it is given.

### One prompt for training, base evaluation, and fine-tuned evaluation
`prompts.py` is the single source of truth. Using an identical prompt and identical
greedy decoding for both evaluations means any improvement comes from the weights alone.

### Evaluation: five metrics, with the limits stated
| Metric | What it tells you |
|---|---|
| Exact match | Strictest check (after lower-casing and whitespace normalisation, string literals preserved). It under-counts correct queries written differently. |
| Exact match, ignoring quote style | Same, but "x" and 'x' count as equal. Separates formatting from real mistakes (the dataset uses double quotes, most models single). |
| Valid SQL rate | Does the query run on the schema without error? Catches hallucinated tables/columns and malformed SQL. |
| Execution accuracy | Gold and predicted queries run on the same database; results are compared. Rewards equivalent queries that exact match would reject. |
| Execution accuracy (non-empty gold) | Same, but only where the gold query returns rows, which removes trivial "both empty" matches. |

**Text values** are quoted both ways in the dataset (`'x'` and `"x"`). Both are handled when
building the synthetic rows and when comparing queries; SQLite reads a double-quoted word that
is not a column name as text.

**Scorer sanity checks.** The unit tests include deliberately wrong queries that must be
rejected: a different string literal, an off-by-one numeric threshold (`> 56` vs `> 57`),
`>` vs `>=`, `AVG` vs `SUM`, `MAX` vs `MIN`, a missing `DISTINCT`, and `ASC` vs `DESC`. To make
threshold errors visible, the synthetic rows contain every number in the gold query plus
its neighbours (n-1, n+1).

**Important limitation, stated honestly:** the dataset contains schemas but *no table rows*.
Running queries on empty tables would make everything match, so `sql_eval.py` fills an
in-memory SQLite database with small deterministic synthetic rows, seeded with the values that
appear in the gold query. This is a good proxy but not identical to running on the original
databases. A wrong query can occasionally still match by coincidence, and execution accuracy
is best read together with exact match and the non-empty-gold variant.
Queries run read-only (`PRAGMA query_only`), only `SELECT`/`WITH` statements are executed,
and each has a 2-second timeout.

### Few-shot baseline
The zero-shot base model is a weak comparison, because prompting alone can teach the
dataset's conventions. `make fewshot K=3` evaluates the base model with K worked examples (the
first K training rows) in the prompt, and `make report` adds a "Stronger baseline" table next to
the fine-tuned results. The committed run uses K=3 (see the results above); the notebook cell 5b
reproduces it. Examples are fixed rather than retrieved per question, which is a deliberately
simple choice and a limit on how strong this baseline is.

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
  `make plot` turns it into `results/loss_curve.png`, which the top of this README embeds.
- **Outcome metrics:** `results/*_metrics.json`, `*_predictions.jsonl` and `RESULTS.md`.
- **Why not MLflow or W&B?** They add an account or a server to set up. For a single,
  reproducible run, config-in-git plus committed logs and results gives the same audit trail
  with no extra moving parts. If we ran many experiments, we would add one.

### Reproducibility record
`make env` writes `results/environment.txt` with the Python, library and GPU versions of the
run. The recorded file (transformers 5.24.0, trl 1.19.0, peft 0.22.0) is the authoritative list of
versions used for the reported numbers.

### Model card, license and CI
- `make modelcard` generates a model card (base model, dataset, metrics, usage snippet) and
  can upload it as the adapter repo's `README.md`, so the Hub page is self-explanatory.
  It replaces the short auto-generated card the Trainer creates.
- The code is MIT licensed. The base model (Qwen2.5-1.5B) is Apache-2.0 and the dataset is
  CC-BY-4.0 (derived from WikiSQL and Spider); keep the attribution if you reuse the adapter.
- GitHub Actions runs lint, format check and the unit tests on Python 3.10 and 3.12 for every
  push and pull request. It installs only the lightweight `dev` extras, so it needs no GPU.

### Tests
`make test` covers the data split (sizes, disjointness, determinism), de-duplication,
prompt formatting, SQL extraction from messy model output, config validation, every metric
(including wrong, invalid and unscorable queries), few-shot prompt construction, the report
builder, the error analysis and the significance test.
GPU code (`train.py`, `evaluate.py`, `modeling.py`) is exercised by running the pipeline, not unit tests.

---

## Known limitations
- **Train and test schemas barely overlap.** The split is random, but only 1.0% of test examples
  share a table schema with the training split (measured, see `results/RESULTS.md`), so schema
  leakage is not a concern here. Questions on the same kind of table are still similar, so a
  split grouped by source dataset would be a stricter test.
- **The test set is about 93% single-table (WikiSQL-style).** Multi-table performance is not
  established: only 14 Spider-style examples, with no change from the base model on them.
  Evaluating on the Spider dev set with its real databases is the natural next step.
- Execution accuracy uses synthetic rows (see above), so it approximates execution on real data.
- The dataset targets simple-to-moderate single-database queries (WikiSQL and Spider derived);
  the model is not evaluated on very large schemas or on other SQL dialects.
- **Not done:** hyperparameter search or ablations (LoRA rank, LoRA vs QLoRA), multiple seeds,
  a stronger few-shot baseline (retrieved or more examples), and a test split grouped by schema.
- Single training run with a fixed seed. Differences of about one point should not be
  over-interpreted on a 200-example test set.
- Library APIs (notably `trl` and `transformers`) change between releases; for example
  `warmup_ratio` was removed, so warmup steps are computed in `schedule.py`. The versions
  used for the reported run are in `results/environment.txt`. `pyproject.toml` sets minimum
  versions; if a newer release breaks a keyword argument, pin the previous version.

