# Results: base vs fine-tuned

Base model: `Qwen/Qwen2.5-1.5B-Instruct`  |  Adapter: `Aishwaya47/qwen2.5-1.5b-text2sql-lora`
Held-out test examples: 200 (scorable: 196, with non-empty gold result: 170)

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Exact match (normalised SQL) | 15.0% | 75.5% | +60.5 pts |
| Exact match, ignoring quote style | 45.0% | 76.0% | +31.0 pts |
| Valid SQL rate (runs on schema) | 97.5% | 99.0% | +1.5 pts |
| Execution accuracy | 61.7% | 88.3% | +26.5 pts |
| Execution accuracy (non-empty gold results) | 57.1% | 87.6% | +30.6 pts |

Share of test examples whose table schema also appears in the training split: 1.0% (random split; see README limitations).

Exact match uses all 200 examples; the execution rows use the 196 scorable ones. 4 gold queries cannot run on SQLite (broken or ambiguous labels), and 2 of them count as exact-match hits for the fine-tuned model. Exact match over the scorable examples only: 76.0%.

## Where the gain comes from

Execution matches by schema style (unscorable examples count as misses).

| Schema style | Examples | Base correct | Fine-tuned correct |
|---|---|---|---|
| WikiSQL-style (single table) | 186 | 111 | 163 |
| Spider-style (multi-table / named schemas) | 14 | 10 | 10 |

The test set is dominated by single-table questions, and the multi-table subset is too small to show whether the gain carries over. See `ERROR_ANALYSIS.md`.

## Stronger baseline: base model with 3 worked examples in the prompt

| Metric | Base (zero-shot) | Base (3-shot) | Fine-tuned |
|---|---|---|---|
| Exact match (normalised SQL) | 15.0% | 41.0% | 75.5% |
| Exact match, ignoring quote style | 45.0% | 43.0% | 76.0% |
| Valid SQL rate (runs on schema) | 97.5% | 97.5% | 99.0% |
| Execution accuracy | 61.7% | 57.1% | 88.3% |
| Execution accuracy (non-empty gold results) | 57.1% | 51.8% | 87.6% |

## Training summary

- Runtime: 28.7 minutes
- Optimizer steps: 626
- Train loss: 0.1527 -> 0.0181
- Validation loss: 0.0538 -> 0.0311

## Examples fixed by fine-tuning

**Question:** What type is the school located in Macon, Georgia?
- Schema: `CREATE TABLE table_1973842_1 (type VARCHAR, location VARCHAR)`
- Gold: `SELECT type FROM table_1973842_1 WHERE location = "Macon, Georgia"`
- Base: `SELECT type FROM table_1973842_1 WHERE location = "Macon, Georgia" AND type LIKE "%school%"`
- Fine-tuned: `SELECT type FROM table_1973842_1 WHERE location = "Macon, Georgia"`

**Question:** Tell me the constructor for david coulthard
- Schema: `CREATE TABLE table_name_10 (constructor VARCHAR, driver VARCHAR)`
- Gold: `SELECT constructor FROM table_name_10 WHERE driver = "david coulthard"`
- Base: `SELECT DISTINCT constructor FROM table_name_10 WHERE driver = "david coulthard"`
- Fine-tuned: `SELECT constructor FROM table_name_10 WHERE driver = "david coulthard"`

**Question:** Who won Silverstone in a round after 10?
- Schema: `CREATE TABLE table_name_90 (name VARCHAR, round VARCHAR, circuit VARCHAR)`
- Gold: `SELECT name FROM table_name_90 WHERE round > 10 AND circuit = "silverstone"`
- Base: `SELECT name FROM table_name_90 WHERE round > '10' AND circuit = 'Silverstone' ORDER BY round ASC LIMIT 1`
- Fine-tuned: `SELECT name FROM table_name_90 WHERE round > 10 AND circuit = "silverstone"`

