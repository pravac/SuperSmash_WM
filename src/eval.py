"""Open-loop rollout evaluation against copy and constant-velocity baselines.

Rollouts start from in-game frames (after the entry countdown). The GRU first
reads `context` real frames to build its hidden state, then predicts open-loop
for up to max(horizons) frames, feeding its own predicted state back in while
using the recorded controller inputs. Baselines start from the same frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines import constant_velocity, copy_last, position_error, rollout as baseline_rollout
from src.dataset import discover_split_files
from src.model import MeleeWorldModel

GAME_START_FRAME = 123  # Melee replays include ~123 frames of frozen entry countdown.


def start_frames(length: int, context: int, horizon: int, starts_per_replay: int) -> np.ndarray:
    """Evenly spaced in-game rollout starts with room for context and horizon."""
    first = max(GAME_START_FRAME, context)
    last = length - 1 - horizon
    if last < first:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.linspace(first, last, starts_per_replay).astype(np.int64))


@torch.no_grad()
def model_rollout(model, replay: dict[str, np.ndarray], starts: np.ndarray, device: torch.device,
                  mean: torch.Tensor, std: torch.Tensor, context: int,
                  horizons: tuple[int, ...], delta_scale: torch.Tensor | None = None) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {horizon: (predicted_state [B,2,12], predicted_action [B,2])}, batched over starts.

    Burn-in uses real states and action states. The rollout then feeds back the model's own
    predicted state and predicted action state, with the real recorded controller inputs.
    """
    state = torch.from_numpy(replay["state"]).float().to(device)
    controller = torch.from_numpy(replay["input"]).float().to(device)
    action = torch.from_numpy(replay["action"]).long().to(device)
    mean, std = mean.to(device), std.to(device)
    scale = delta_scale.to(device) if delta_scale is not None else torch.ones_like(std)
    starts_t = torch.from_numpy(starts).to(device)
    batch = len(starts)
    ids = {
        "character": torch.from_numpy(replay["character"].astype(np.int64)).to(device).expand(batch, 2),
        "stage": torch.from_numpy(replay["stage"].astype(np.int64)).to(device).expand(batch, 1),
    }

    hidden = None
    if context > 0:
        offsets = torch.arange(-context, 0, device=device)
        index = starts_t[:, None] + offsets[None, :]  # [B, context]
        burn_state = (state[index] - mean) / std
        hidden = model(burn_state, controller[index], action=action[index], **ids)["hidden"]

    current = (state[starts_t][:, None] - mean) / std  # [B, 1, 2, 12], normalized
    current_action = action[starts_t][:, None]  # [B, 1, 2]
    outputs = {}
    for step in range(1, max(horizons) + 1):
        controller_t = controller[starts_t + step - 1][:, None]
        output = model(current, controller_t, hidden, action=current_action, **ids)
        hidden = output["hidden"]
        current = current + output["state_delta"] * scale
        current_action = output["action_logits"].argmax(dim=-1)
        if step in horizons:
            denormalized = (current * std + mean)[:, 0].cpu().numpy()
            outputs[step] = (denormalized, current_action[:, 0].cpu().numpy())
    return outputs


def evaluate(model, files: list[Path], device: torch.device, mean: torch.Tensor, std: torch.Tensor,
             context: int = 60, starts_per_replay: int = 20, horizons: tuple[int, ...] = (1, 10, 60),
             delta_scale: torch.Tensor | None = None) -> dict:
    model.eval()
    names = ("model", "copy_last", "constant_velocity")
    position = {name: {h: [] for h in horizons} for name in names}
    action_accuracy = {name: {h: [] for h in horizons} for name in ("model", "copy_last")}
    rollouts = 0

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            replay = {key: data[key].copy() for key in ("state", "input", "action", "character", "stage")}
        starts = start_frames(len(replay["state"]), context, max(horizons), starts_per_replay)
        if len(starts) == 0:
            continue
        rollouts += len(starts)

        predicted = model_rollout(model, replay, starts, device, mean, std, context, horizons, delta_scale)
        initial = replay["state"][starts]
        baselines = {
            "copy_last": baseline_rollout(initial, None, copy_last, horizons),
            "constant_velocity": baseline_rollout(initial, None, constant_velocity, horizons),
        }
        for h in horizons:
            target = replay["state"][starts + h]
            target_action = replay["action"][starts + h]
            position["model"][h].append(position_error(predicted[h][0], target))
            for name, outputs in baselines.items():
                position[name][h].append(position_error(outputs[h], target))
            action_accuracy["model"][h].append(float((predicted[h][1] == target_action).mean()))
            action_accuracy["copy_last"][h].append(float((replay["action"][starts] == target_action).mean()))

    def mean_of(values):
        return float(np.mean(values)) if values else None

    summary = {
        "replays": len(files),
        "rollouts": rollouts,
        "context_frames": context,
    }
    for name in names:
        summary[name] = {"position_error": {str(h): mean_of(position[name][h]) for h in horizons}}
        if name in action_accuracy:
            summary[name]["action_accuracy"] = {str(h): mean_of(action_accuracy[name][h]) for h in horizons}
    summary["uplift"] = position_uplift(summary, horizons)
    return summary


def uplift(reference: float | None, candidate: float | None) -> float | None:
    """Percent reduction in error versus a reference; positive means the candidate is better."""
    if reference is None or candidate is None or reference == 0:
        return None
    return 100.0 * (reference - candidate) / reference


def position_uplift(summary: dict, horizons: tuple[int, ...]) -> dict:
    """Model position-error uplift versus each baseline and versus the best baseline per horizon."""
    model = summary["model"]["position_error"]
    result = {}
    for baseline in ("copy_last", "constant_velocity"):
        reference = summary[baseline]["position_error"]
        result[f"vs_{baseline}"] = {str(h): uplift(reference[str(h)], model[str(h)]) for h in horizons}
    best = {
        str(h): min(summary[b]["position_error"][str(h)] for b in ("copy_last", "constant_velocity"))
        for h in horizons
    }
    result["vs_best_baseline"] = {str(h): uplift(best[str(h)], model[str(h)]) for h in horizons}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays"))
    parser.add_argument("--runs", type=Path, default=Path("runs/gru_v1"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-replays", type=int)
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--starts-per-replay", type=int, default=20)
    parser.add_argument("--delta-norm", action="store_true", help="Checkpoint was trained with --delta-norm")
    parser.add_argument("--output", type=Path, help="Defaults to <runs>/eval.json")
    args = parser.parse_args()

    stats = json.loads((args.runs / "stats.json").read_text())
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)
    delta_scale = None
    if args.delta_norm:
        delta_scale = torch.tensor(stats["delta_std"], dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = MeleeWorldModel(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model"])

    files = discover_split_files(args.processed, args.split)[: args.max_replays]
    summary = evaluate(model, files, device, mean, std, args.context, args.starts_per_replay,
                       delta_scale=delta_scale)
    summary["checkpoint"] = str(args.checkpoint)
    summary["checkpoint_epoch"] = checkpoint.get("epoch")
    summary["model_config"] = checkpoint.get("model_config", {})
    summary["split"] = args.split

    output = args.output or args.runs / "eval.json"
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
