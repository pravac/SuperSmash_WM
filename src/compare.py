"""Compare eval.json files: position error and uplift versus a reference run and the best baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval import DISCRETE_FIELDS, FIELDS, uplift

HORIZONS = ("1", "10", "60")


def best_baseline(summary: dict) -> dict[str, float]:
    return {
        h: min(summary[b]["position_error"][h] for b in ("copy_last", "constant_velocity"))
        for h in HORIZONS
    }


def compare(reference: dict, candidates: dict[str, dict]) -> str:
    ref_error = reference["model"]["position_error"]
    header = "| Run | " + " | ".join(f"{h}f error" for h in HORIZONS)
    header += " | " + " | ".join(f"{h}f vs ref" for h in HORIZONS)
    header += " | " + " | ".join(f"{h}f vs best baseline" for h in HORIZONS) + " |"
    lines = [header, "|" + "---|" * (1 + 3 * len(HORIZONS))]
    for name, summary in candidates.items():
        error = summary["model"]["position_error"]
        best = best_baseline(summary)
        cells = [f"{error[h]:.2f}" for h in HORIZONS]
        cells += [f"{uplift(ref_error[h], error[h]):+.1f}%" for h in HORIZONS]
        cells += [f"{uplift(best[h], error[h]):+.1f}%" for h in HORIZONS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.0f}%"


def compare_fields(candidates: dict[str, dict], horizon: str) -> str:
    """Per-field MAE at one horizon for each run, with the best baseline as the first row."""
    first = next(iter(candidates.values()))
    lines = ["| Run | " + " | ".join(FIELDS) + " |", "|" + "---|" * (1 + len(FIELDS))]
    best = {f: min(first[b]["field_mae"][horizon][f] for b in ("copy_last", "constant_velocity")) for f in FIELDS}
    lines.append("| best baseline | " + " | ".join(f"{best[f]:.3g}" for f in FIELDS) + " |")
    for name, summary in candidates.items():
        mae = summary["model"]["field_mae"][horizon]
        lines.append(f"| {name} | " + " | ".join(f"{mae[f]:.3g} ({percent(uplift(best[f], mae[f]))})" for f in FIELDS) + " |")
    lines.append("")
    lines.append("| Run | " + " | ".join(f"{f} acc" for f in DISCRETE_FIELDS) + " |")
    lines.append("|" + "---|" * (1 + len(DISCRETE_FIELDS)))
    copy_acc = first["copy_last"]["field_accuracy"][horizon]
    lines.append("| copy_last | " + " | ".join(f"{copy_acc[f]:.3f}" for f in DISCRETE_FIELDS) + " |")
    for name, summary in candidates.items():
        acc = summary["model"]["field_accuracy"][horizon]
        lines.append(f"| {name} | " + " | ".join(f"{acc[f]:.3f}" for f in DISCRETE_FIELDS) + " |")
    return "\n".join(lines)


def compare_events(candidates: dict[str, dict], horizon: str) -> str:
    """Position error by event type at one horizon: model (uplift vs best baseline), plus baselines."""
    first = next(iter(candidates.values()))
    events = list(first["events"])
    lines = ["| Run | " + " | ".join(f"{e} (n={first['events'][e][horizon]['rollouts']})" for e in events) + " |",
             "|" + "---|" * (1 + len(events))]
    for baseline in ("copy_last", "constant_velocity"):
        cells = [first["events"][e][horizon][baseline] for e in events]
        lines.append(f"| {baseline} | " + " | ".join("n/a" if c is None else f"{c:.2f}" for c in cells) + " |")
    for name, summary in candidates.items():
        cells = []
        for e in events:
            row = summary["events"][e][horizon]
            cells.append("n/a" if row["model"] is None else f"{row['model']:.2f} ({percent(row['uplift_vs_best_baseline'])})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True, help="eval.json of the reference model")
    parser.add_argument("evals", type=Path, nargs="+", help="eval.json files to compare (name = parent folder)")
    parser.add_argument("--fields", action="store_true", help="Also print per-field error tables")
    parser.add_argument("--events", action="store_true", help="Also print position error by event type")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text())
    candidates = {f"{path.parent.name}/{path.stem}": json.loads(path.read_text()) for path in args.evals}
    print(compare(reference, candidates))
    if args.fields:
        for horizon in HORIZONS:
            print(f"\n### Per-field error at {horizon} frame(s): MAE (uplift vs best baseline)\n")
            print(compare_fields(candidates, horizon))
    if args.events:
        for horizon in HORIZONS:
            print(f"\n### Position error by event within the first {horizon} frame(s): model (uplift vs best baseline)\n")
            print(compare_events(candidates, horizon))


if __name__ == "__main__":
    main()
