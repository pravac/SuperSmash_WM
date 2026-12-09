"""Long-horizon check: how far the dream drifts from the real game over 10-second clips.

Both players' real recorded inputs drive the world model from a real moment (after one second of
real burn-in), exactly like the "check the dream" mode of src/play.py, for up to 10 seconds.
Reports the distance between dream and real positions (mean of the two players, game units) at
several times, as median and mean over clips, plus the share of clips with a real KO so far
(respawns are not modelled, so a KO usually breaks the clip).

    python -m src.eval_long --world-model runs/<wm>/best.pt --output runs/<wm>/eval_long.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.dataset import discover_split_files, load_replay
from src.eval import GAME_START_FRAME
from src.imagine import LAST_DEATH_ACTION, load_world_model
from src.play import CLIP_FRAMES, DreamGame

MARKS = (10, 30, 60, 120, 300, 590)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-replays", type=int, default=300)
    parser.add_argument("--clips", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(0)
    torch.manual_seed(0)
    world = load_world_model(args.world_model, device)
    files = discover_split_files(args.processed, args.split)[:args.max_replays]
    replays = [r for r in map(load_replay, files) if r["state"].shape[0] > GAME_START_FRAME + 60 + CLIP_FRAMES]
    game = DreamGame(world, {}, replays, device, "watch")
    drift = {m: [] for m in MARKS}
    ko = {m: [] for m in MARKS}
    for _ in range(args.clips):
        game.reset()
        real_actions = game.real_actions[0, game.context - 1:]
        knocked = False
        for frame in range(1, CLIP_FRAMES):
            snapshot = game.step([0.0] * 12)
            if game.over:
                break
            knocked = knocked or bool((real_actions[frame] <= LAST_DEATH_ACTION).any())
            if frame in drift:
                drift[frame].append(snapshot["drift"])
                ko[frame].append(knocked)
    summary = {"world_model": str(args.world_model), "clips": args.clips, "seconds": {}}
    for mark in MARKS:
        values, knocked = np.array(drift[mark]), np.array(ko[mark], dtype=bool)
        summary["seconds"][f"{mark / 60:.1f}"] = {
            "median": float(np.median(values)), "mean": float(values.mean()),
            "median_without_ko": float(np.median(values[~knocked])) if (~knocked).any() else None,
            "ko_share": float(knocked.mean()),
        }
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
