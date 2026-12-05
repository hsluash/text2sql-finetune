"""Plots for the README: training curves and the base vs fine-tuned comparison.

Usage:
    python -m text2sql.plot [--results-dir results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2sql.report import _read_jsonl, quote_insensitive_exact_match


def extract_series(log_history: list[dict]) -> dict[str, list[tuple[int, float]]]:
    """Split the Trainer log into (step, value) series. Pure Python, no matplotlib."""

    def pick(key: str) -> list[tuple[int, float]]:
        return [(e["step"], e[key]) for e in log_history if key in e and "step" in e]

    return {
        "train_loss": pick("loss"),
        "eval_loss": pick("eval_loss"),
        "learning_rate": pick("learning_rate"),
    }


def plot_training_log(log_path: str | Path, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")  # headless: no display needed on Colab or CI
    import matplotlib.pyplot as plt

    series = extract_series(json.loads(Path(log_path).read_text(encoding="utf-8")))
    fig, (ax_loss, ax_lr) = plt.subplots(1, 2, figsize=(11, 4))

    for key, label, marker in (("train_loss", "train", None), ("eval_loss", "validation", "o")):
        if series[key]:
            steps, values = zip(*series[key], strict=True)
            ax_loss.plot(steps, values, marker=marker, label=label)
    ax_loss.set(xlabel="optimizer step", ylabel="loss", title="Loss (SQL tokens only)")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    if series["learning_rate"]:
        steps, values = zip(*series["learning_rate"], strict=True)
        ax_lr.plot(steps, values, color="tab:green")
    ax_lr.set(xlabel="optimizer step", ylabel="learning rate", title="Learning-rate schedule")
    ax_lr.grid(alpha=0.3)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_results_comparison(results_dir: str | Path, out_path: str | Path) -> Path:
    """Grouped bar chart of the headline metrics, base vs fine-tuned."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path(results_dir)
    base = json.loads((d / "base_metrics.json").read_text(encoding="utf-8"))
    tuned = json.loads((d / "finetuned_metrics.json").read_text(encoding="utf-8"))
    base_preds = _read_jsonl(d / "base_predictions.jsonl")
    tuned_preds = _read_jsonl(d / "finetuned_predictions.jsonl")

    labels = ["Exact match", "Exact match\n(ignoring quotes)", "Valid SQL", "Execution\naccuracy"]
    base_vals = [
        base["exact_match"],
        quote_insensitive_exact_match(base_preds),
        base["valid_sql_rate"],
        base["execution_accuracy"],
    ]
    tuned_vals = [
        tuned["exact_match"],
        quote_insensitive_exact_match(tuned_preds),
        tuned["valid_sql_rate"],
        tuned["execution_accuracy"],
    ]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(labels))
    width = 0.38
    bars_base = ax.bar(
        [i - width / 2 for i in x], [v * 100 for v in base_vals], width, label="Base"
    )
    bars_tuned = ax.bar(
        [i + width / 2 for i in x], [v * 100 for v in tuned_vals], width, label="Fine-tuned"
    )
    for bar in (*bars_base, *bars_tuned):
        ax.annotate(
            f"{bar.get_height():.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(list(x), labels)
    ax.set(
        ylabel="% of test examples",
        ylim=(0, 110),
        title="Base vs fine-tuned (200 held-out examples)",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    d = Path(args.results_dir)
    out = plot_training_log(d / "training_log.json", d / "loss_curve.png")
    print(f"Saved {out}")
    if (d / "base_metrics.json").exists() and (d / "finetuned_metrics.json").exists():
        print(f"Saved {plot_results_comparison(d, d / 'results_comparison.png')}")


if __name__ == "__main__":
    main()
