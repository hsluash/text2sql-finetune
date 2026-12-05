"""Plot training / validation loss and learning rate from ``training_log.json``.

Usage:
    python -m text2sql.plot [--results-dir results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    d = Path(args.results_dir)
    out = plot_training_log(d / "training_log.json", d / "loss_curve.png")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
