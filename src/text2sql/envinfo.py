"""Record the exact environment a run used, so results can be reproduced.

Usage:
    python -m text2sql.envinfo [--results-dir results]
"""

from __future__ import annotations

import argparse
import platform
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "huggingface_hub",
    "tensorboard",
    "pydantic",
)


def collect_environment(packages: tuple[str, ...] = PACKAGES) -> dict:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:  # torch missing or broken: environment report must never crash
        pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu,
        "packages": versions,
    }


def format_environment(info: dict) -> str:
    lines = [
        f"python: {info['python']}",
        f"platform: {info['platform']}",
        f"gpu: {info['gpu'] or 'none detected'}",
        "packages:",
    ]
    lines += [f"  {n}=={v or 'NOT INSTALLED'}" for n, v in info["packages"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = format_environment(collect_environment())
    (out / "environment.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
