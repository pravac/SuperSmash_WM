"""Plot position error versus rollout horizon (1-60 frames) for models and both baselines.

Usage:
    python -m src.plot_results --output runs/error_vs_horizon.png \
        "Reference GRU=runs/gru_v1_equal/eval_best.json" "GRU kin+roll10=runs/gru_kin_roll10/eval_best.json"

Baselines are taken from the first eval file (all runs share the same test rollouts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-4 of the validated reference palette (light mode), assigned in fixed order.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"
BASELINES = (("constant_velocity", "Constant-velocity"), ("copy_last", "Copy-last"))


def parse_run(spec: str) -> tuple[str, Path]:
    label, _, path = spec.partition("=")
    if not path:
        path = label
        label = Path(path).parent.name
    return label, Path(path)


def plot(runs: list[tuple[str, dict]], output: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    first = runs[0][1]["position_error_curve"]
    horizons = list(range(1, len(first["model"]) + 1))

    series = [(label, first[key], "--") for key, label in BASELINES]
    series += [(label, summary["position_error_curve"]["model"], "-") for label, summary in runs]

    ends = []
    for index, (label, values, style) in enumerate(series):
        color = SERIES_COLORS[index]
        ax.plot(horizons, values, linestyle=style, linewidth=2, color=color, label=label)
        ax.plot(horizons[-1], values[-1], "o", markersize=8, color=color,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ends.append([values[-1], label])

    # Direct labels at the line ends (only for up to 4 lines; beyond that the legend carries identity),
    # nudged apart so they never overlap.
    if len(series) > 4:
        ends = []
    ends.sort()
    low, high = ax.get_ylim()
    gap = (high - low) * 0.045
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, label in ends:
        ax.annotate(label, (horizons[-1], y), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT_PRIMARY)

    ax.set_xlim(1, horizons[-1])
    ax.set_ylim(bottom=0)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Rollout horizon (frames, 60 = 1 second)", color=TEXT_SECONDARY)
    ax.set_ylabel("Mean position error (game units)", color=TEXT_SECONDARY)
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT_PRIMARY)
    fig.subplots_adjust(right=0.78 if ends else 0.95)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help='"Label=path/to/eval.json" (label optional)')
    parser.add_argument("--output", type=Path, default=Path("runs/error_vs_horizon.png"))
    parser.add_argument("--title", default="Open-loop position error vs horizon (test split)")
    args = parser.parse_args()

    runs = []
    for spec in args.runs:
        label, path = parse_run(spec)
        runs.append((label, json.loads(path.read_text())))
    if len(runs) + len(BASELINES) > len(SERIES_COLORS):
        raise SystemExit(f"At most {len(SERIES_COLORS) - len(BASELINES)} runs per plot")
    plot(runs, args.output, args.title)
    print(args.output)


if __name__ == "__main__":
    main()
