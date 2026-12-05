"""Plot world-model and baseline position error versus rollout horizon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=Path, default=Path("runs/gru_v1/eval.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/gru_v1/error_vs_horizon.png"))
    args = parser.parse_args()

    results = json.loads(args.eval.read_text())
    horizons = [1, 10, 60]
    series = ("model", "copy_last", "constant_velocity")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in series:
        values = results[name].get("position_error", {})
        ax.plot(horizons, [values.get(str(h), float("nan")) for h in horizons], marker="o", label=name)

    ax.set_xlabel("Rollout horizon (frames)")
    ax.set_ylabel("Mean position error")
    ax.set_title("Melee World Model v1 Rollout Error")
    ax.set_xticks(horizons)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
