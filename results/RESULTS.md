# Results: base vs fine-tuned

Base model: `Qwen/Qwen2.5-1.5B-Instruct`  |  Adapter: `Aishwaya47/qwen2.5-1.5b-text2sql-lora`
Held-out test examples: 200 (scorable: 196, with non-empty gold result: 170)

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Exact match (normalised SQL) | 15.0% | 75.0% | +60.0% |
| Valid SQL rate (runs on schema) | 97.5% | 99.0% | +1.5% |
| Execution accuracy | 61.7% | 87.8% | +26.0% |
| Execution accuracy (non-empty gold results) | 57.1% | 87.1% | +30.0% |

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

