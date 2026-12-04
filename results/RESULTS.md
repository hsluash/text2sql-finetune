# Results: base vs fine-tuned

Base model: `Qwen/Qwen2.5-1.5B-Instruct`  |  Adapter: `Aishwaya47/qwen2.5-1.5b-text2sql-lora`
Held-out test examples: 200 (scorable: 196, with non-empty gold result: 61)

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Exact match (normalised SQL) | 18.0% | 77.0% | +59.0% |
| Valid SQL rate (runs on schema) | 97.5% | 99.0% | +1.5% |
| Execution accuracy | 89.8% | 94.4% | +4.6% |
| Execution accuracy (non-empty gold results) | 82.0% | 91.8% | +9.8% |

Share of test examples whose table schema also appears in the training split: 1.0% (random split; see README limitations).

## Training summary

- Runtime: 28.7 minutes
- Optimizer steps: 626
- Train loss: 0.1527 -> 0.0181
- Validation loss: 0.0538 -> 0.0311

## Examples fixed by fine-tuning

**Question:** What is the first date of election for the incumbent that was re-elected in the South Carolina 1 district?
- Schema: `CREATE TABLE table_name_45 (first_elected VARCHAR, result VARCHAR, district VARCHAR)`
- Gold: `SELECT first_elected FROM table_name_45 WHERE result = "re-elected" AND district = "south carolina 1"`
- Base: `SELECT MIN(first_elected) FROM table_name_45 WHERE result = 're-elected' AND district = 'south carolina 1'`
- Fine-tuned: `SELECT first_elected FROM table_name_45 WHERE result = "re-elected" AND district = "south carolina 1"`

**Question:** What's the latitude when the longitude is 152.0e later than 1997?
- Schema: `CREATE TABLE table_name_66 (latitude VARCHAR, year_named VARCHAR, longitude VARCHAR)`
- Gold: `SELECT latitude FROM table_name_66 WHERE year_named > 1997 AND longitude = "152.0e"`
- Base: `SELECT latitude FROM table_name_66 WHERE longitude = '152.0' AND year_named = '1997' - INTERVAL '1 YEAR'`
- Fine-tuned: `SELECT latitude FROM table_name_66 WHERE year_named = "1997" AND longitude > "152.0e"`

**Question:** What's the original artist of the song performed in the top 3 episode?
- Schema: `CREATE TABLE table_12310814_1 (original_artist VARCHAR, episode VARCHAR)`
- Gold: `SELECT original_artist FROM table_12310814_1 WHERE episode = "Top 3"`
- Base: `SELECT original_artist FROM table_12310814_1 ORDER BY episode ASC LIMIT 3`
- Fine-tuned: `SELECT original_artist FROM table_12310814_1 WHERE episode = "Top 3"`

