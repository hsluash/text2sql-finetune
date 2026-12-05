"""Is the base -> fine-tuned gain real, or sampling noise on 200 examples?

Compares the two saved prediction files example by example (no GPU, no model needed):

* **Fixed / broken**: queries the fine-tuned model got right and the base got wrong, and vice versa.
* **McNemar exact test** on those discordant pairs (two-sided p-value).
* **Paired bootstrap** 95% confidence interval for the change in execution accuracy.

Every test example counts, so a query that cannot be scored on its synthetic schema is a miss.
That makes the numbers slightly lower than the headline accuracy, which excludes such rows.

Usage:
    python -m text2sql.significance [--results-dir results]
"""

from __future__ import annotations

import argparse
import json
import random
from math import comb
from pathlib import Path

N_BOOTSTRAP = 10_000
SEED = 42


def mcnemar_exact_p(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar p-value (binomial test, p=0.5) on the discordant pairs."""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(
    base_hits: list[bool],
    ft_hits: list[bool],
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% CI of (fine-tuned accuracy - base accuracy), resampling examples as pairs."""
    n = len(base_hits)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(ft_hits[i] - base_hits[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


def compare(base_preds: list[dict], ft_preds: list[dict]) -> dict:
    """Paired comparison of execution match between two prediction files."""
    if len(base_preds) != len(ft_preds):
        raise ValueError("Prediction files have different lengths.")
    for b, f in zip(base_preds, ft_preds, strict=True):
        if b["question"] != f["question"] or b["gold"] != f["gold"]:
            raise ValueError("Prediction files are not aligned on the same test examples.")

    base_hits = [bool(p["exec_match"]) for p in base_preds]
    ft_hits = [bool(p["exec_match"]) for p in ft_preds]
    fixed = sum(f and not b for b, f in zip(base_hits, ft_hits, strict=True))
    broken = sum(b and not f for b, f in zip(base_hits, ft_hits, strict=True))
    low, high = paired_bootstrap_ci(base_hits, ft_hits)
    n = len(base_hits)
    return {
        "n_examples": n,
        "base_correct": sum(base_hits),
        "finetuned_correct": sum(ft_hits),
        "fixed_by_finetuning": fixed,
        "broken_by_finetuning": broken,
        "mcnemar_p_value": mcnemar_exact_p(fixed, broken),
        "accuracy_change_pts": round(100 * (sum(ft_hits) - sum(base_hits)) / n, 1),
        "ci95_low_pts": round(100 * low, 1),
        "ci95_high_pts": round(100 * high, 1),
    }


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    d = Path(args.results_dir)
    result = compare(
        _read_jsonl(d / "base_predictions.jsonl"), _read_jsonl(d / "finetuned_predictions.jsonl")
    )
    (d / "significance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
