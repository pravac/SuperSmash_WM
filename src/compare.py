"""Compare eval.json files: position error and uplift versus a reference run and the best baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval import uplift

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True, help="eval.json of the reference model")
    parser.add_argument("evals", type=Path, nargs="+", help="eval.json files to compare (name = parent folder)")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text())
    candidates = {f"{path.parent.name}/{path.stem}": json.loads(path.read_text()) for path in args.evals}
    print(compare(reference, candidates))


if __name__ == "__main__":
    main()
