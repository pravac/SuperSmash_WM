"""Open-loop rollout evaluation against copy and constant-velocity baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines import constant_velocity, copy_last, position_error, rollout as baseline_rollout
from src.dataset import discover_split_files
from src.model import MeleeWorldModel


def rollout(model, replay: dict[str, np.ndarray], checkpoint: Path, device: torch.device,
            mean: torch.Tensor, std: torch.Tensor, horizons=(1, 10, 60)) -> dict:
    state = replay["state"]
    controller = replay["input"]
    action = replay["action"]

    current = torch.from_numpy(state[0:1].copy()).float().unsqueeze(0).to(device)
    predicted_actions = []
    position_errors = {h: [] for h in horizons}
    action_errors = {h: [] for h in horizons}

    model.eval()
    with torch.no_grad():
        for horizon in range(1, max(horizons) + 1):
            if horizon >= len(state):
                break
            controller_t = torch.from_numpy(controller[horizon - 1:horizon].copy()).float().unsqueeze(0).to(device)
            normalized = (current - mean.to(device)) / std.to(device)
            output = model(normalized, controller_t)
            predicted_delta = output["state_delta"]
            next_normalized = normalized + predicted_delta
            current = next_normalized * std.to(device) + mean.to(device)

            if horizon in horizons:
                target = torch.from_numpy(state[horizon:horizon + 1]).float().to(device)
                position_errors[horizon].append(position_error(current.cpu().numpy(), target.cpu().numpy()))
                logits = output["action_logits"][0, -1]
                predicted_actions.append(logits.argmax(dim=-1).cpu().numpy())
                target_actions = action[horizon]
                action_errors[horizon].append(float((predicted_actions[-1] == target_actions).mean()))

    return {
        "position_error": {str(h): float(np.mean(v)) if v else None for h, v in position_errors.items()},
        "action_accuracy": {str(h): float(np.mean(v)) if v else None for h, v in action_errors.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays"))
    parser.add_argument("--runs", type=Path, default=Path("runs/gru_v1"))
    args = parser.parse_args()

    stats = json.loads((args.runs / "stats.json").read_text())
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MeleeWorldModel().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])

    test_files = discover_split_files(args.processed, "test")
    results = []
    for path in test_files[:20]:
        with np.load(path, allow_pickle=False) as data:
            replay = {key: data[key].copy() for key in ("state", "input", "action")}
        results.append(rollout(model, replay, args.checkpoint, device, mean, std))

    summary = {"model": {}, "copy_last": {}, "constant_velocity": {}}
    for metric in ("position_error", "action_accuracy"):
        summary["model"][metric] = {}
        horizon_keys = results[0][metric].keys() if results else ("1", "10", "60")
        for horizon in horizon_keys:
            values = [row[metric][horizon] for row in results if row[metric][horizon] is not None]
            summary["model"][metric][horizon] = float(np.mean(values)) if values else None

    baseline_position = {"copy_last": {h: [] for h in (1, 10, 60)}, "constant_velocity": {h: [] for h in (1, 10, 60)}}
    for path in test_files[:20]:
        with np.load(path, allow_pickle=False) as data:
            state = data["state"]
        for name, predictor in (("copy_last", copy_last), ("constant_velocity", constant_velocity)):
            outputs = baseline_rollout(state[0:1].copy(), np.zeros((60, 2, 12)), predictor)
            for horizon in (1, 10, 60):
                if horizon >= len(state) or horizon not in outputs:
                    continue
                baseline_position[name][horizon].append(position_error(outputs[horizon], state[horizon:horizon + 1]))

    for name in ("copy_last", "constant_velocity"):
        summary[name]["position_error"] = {
            str(h): float(np.mean(values)) if values else None
            for h, values in baseline_position[name].items()
        }

    output = args.runs / "eval.json"
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
