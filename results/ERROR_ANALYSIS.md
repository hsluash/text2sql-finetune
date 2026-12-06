# Error analysis (fine-tuned model)

## Where the gain comes from

Execution matches per schema style (unscorable examples count as misses).

| Schema style | Examples | Base correct | Fine-tuned correct |
|---|---|---|---|
| WikiSQL-style (single table) | 186 | 111 | 163 |
| Spider-style (multi-table / named schemas) | 14 | 10 | 10 |

Style is inferred from the table names (WikiSQL auto-names its tables), so it is a heuristic. The multi-table subset is small, so it cannot support a claim either way.

## Gold queries that cannot run

4 of 200 gold queries cannot run on SQLite, so they are left out of the execution metrics. 3 of them are one dataset artefact: a question about a crowd of "22,449" has the gold `crowd > 22 OFFSET 449`, because the number was split at the comma. Exact match still counts these rows, and 2 of them are exact-match hits for the fine-tuned model, which simply reproduced the broken pattern.

Exact match over all 200 examples: 75.5%. Exact match over the scorable examples only: 76.0%.

## How each model's mistakes break down

Examples whose execution result differs from gold, by heuristic category.

| Category | Base (zero-shot) | Base (few-shot) | Fine-tuned |
|---|---|---|---|
| Text literal differs only in letter case | 34 | 35 | 3 |
| Aggregation differs (COUNT/SUM/AVG/MIN/MAX added, dropped or swapped) | 8 | 10 | 9 |
| Literal value differs (text or number) | 9 | 13 | 5 |
| Comparison operator differs | 1 | 1 | 3 |
| Multi-table query differs (aliases, join order or grouping) | 1 | 1 | 1 |
| Prediction is not valid SQL | 5 | 5 | 2 |
| Other structural difference | 17 | 19 | 0 |
| Gold query cannot run on SQLite | 4 | 4 | 4 |
| **Total** | **79** | **88** | **27** |

Letter-case mistakes are text values written with different capitalisation than the gold (for example `"new york 4"` instead of `"New York 4"`). SQLite compares text case-sensitively, so on real data these queries would return nothing.

## What the fine-tuned model still gets wrong

27 of 200 examples do not match the gold result. Categories are rule-based heuristics; each example is the first one in its group.

| Category | Count |
|---|---|
| Aggregation differs (COUNT/SUM/AVG/MIN/MAX added, dropped or swapped) | 9 |
| Literal value differs (text or number) | 5 |
| Gold query cannot run on SQLite | 4 |
| Comparison operator differs | 3 |
| Text literal differs only in letter case | 3 |
| Prediction is not valid SQL | 2 |
| Multi-table query differs (aliases, join order or grouping) | 1 |

**Aggregation differs (COUNT/SUM/AVG/MIN/MAX added, dropped or swapped)**
- Question: What position has less than 6 Points?
- Gold: `SELECT COUNT(position) FROM table_name_63 WHERE points < 6`
- Prediction: `SELECT position FROM table_name_63 WHERE points < 6`

**Literal value differs (text or number)**
- Question: How many goals when the score is 3-0 in the euro 2012 q?
- Gold: `SELECT COUNT(goal) FROM table_name_61 WHERE competition = "euro 2012 q" AND score = "3-0"`
- Prediction: `SELECT COUNT(goal) FROM table_name_61 WHERE competition = "euro 2012" AND score = "3-0"`

**Gold query cannot run on SQLite**
- Question: Show the names of customers who have at least 2 mailshots with outcome code 'Order'.
- Gold: `SELECT T2.customer_name FROM mailshot_customers AS T1 JOIN customers AS T2 ON T1.customer_id = T2.customer_id WHERE outcome_code = 'Order' GROUP BY T1.customer_id HAVING COUNT(*) >= 2`
- Prediction: `SELECT T1.customer_name FROM customers AS T1 JOIN mailshot_customers AS T2 ON T1.customer_id = T2.customer_id WHERE T2.outcome_code = 'Order' GROUP BY T1.customer_name HAVING COUNT(*) >= 2`

**Comparison operator differs**
- Question: What's the latitude when the longitude is 152.0e later than 1997?
- Gold: `SELECT latitude FROM table_name_66 WHERE year_named > 1997 AND longitude = "152.0e"`
- Prediction: `SELECT latitude FROM table_name_66 WHERE year_named = "1997" AND longitude > "152.0e"`

**Text literal differs only in letter case**
- Question: What is every specialization with the website Jstu.edu.bd
- Gold: `SELECT specialization FROM table_2112260_1 WHERE website = "jstu.edu.bd"`
- Prediction: `SELECT specialization FROM table_2112260_1 WHERE website = "Jstu.edu.bd"`

**Prediction is not valid SQL**
- Question: What is the TV Channel of TV series with Episode "A Love of a Lifetime"? List the TV Channel's series name.
- Gold: `SELECT T1.series_name FROM TV_Channel AS T1 JOIN TV_series AS T2 ON T1.id = T2.Channel WHERE T2.Episode = "A Love of a Lifetime"`
- Prediction: `SELECT T1.series_name FROM TV_series AS T1 JOIN TV_Channel AS T2 ON T1.Channel = T2.id WHERE T1.Episode = "A Love of a Lifetime"`

**Multi-table query differs (aliases, join order or grouping)**
- Question: Find the name of the teacher who teaches the largest number of students.
- Gold: `SELECT T2.firstname, T2.lastname FROM list AS T1 JOIN teachers AS T2 ON T1.classroom = T2.classroom GROUP BY T2.firstname, T2.lastname ORDER BY COUNT(*) DESC LIMIT 1`
- Prediction: `SELECT T1.firstname, T1.lastname FROM teachers AS T1 JOIN list AS T2 ON T1.classroom = T2.classroom GROUP BY T1.classroom ORDER BY COUNT(*) DESC LIMIT 1`

Several aggregation and join failures are not clear model errors: the gold label is ambiguous (for example `AVG` for "how many losses"), and a join that swaps the T1/T2 aliases can be correct but still fail the synthetic-row comparison.
