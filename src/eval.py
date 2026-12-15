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
from src.dynamics import next_state as step_state
from src.model import MeleeWorldModel

GAME_START_FRAME = 123

# State field order, matching src/parser.py.
FIELDS = ("x", "y", "velocity_x", "velocity_y", "percent", "shield", "facing",
          "jumps_left", "hitstun", "action_frame", "stocks", "airborne")
# Whole-number fields, also scored by exact-match accuracy. Facing is -1/+1, so it is scored by sign.
DISCRETE_FIELDS = ("facing", "jumps_left", "stocks", "airborne")


CLIFF_CATCH = 252  # action state id for grabbing the ledge
TELEPORT_SPEED = 20.0  # units per frame; normal movement stays under ~12, respawns jump 200+
EVENTS = ("hit", "landing", "ledge_grab", "respawn")


def frame_events(state: np.ndarray, action: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame flags [frames]: did an event happen to either player between frame t-1 and t?"""
    previous_state = np.concatenate([state[:1], state[:-1]])
    previous_action = np.concatenate([action[:1], action[:-1]])
    percent, airborne = FIELDS.index("percent"), FIELDS.index("airborne")
    flags = {
        "hit": state[..., percent] > previous_state[..., percent],
        "landing": (previous_state[..., airborne] == 1) & (state[..., airborne] == 0),
        "ledge_grab": (action == CLIFF_CATCH) & (previous_action != CLIFF_CATCH),
        "respawn": np.linalg.norm(state[..., 2:4], axis=-1) > TELEPORT_SPEED,
    }
    return {name: flag.any(axis=-1) for name, flag in flags.items()}


def window_events(events: dict[str, np.ndarray], starts: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """Per-rollout flags [B]: did each event happen in frames start+1 .. start+horizon? Plus 'none'."""
    result = {}
    for name, flag in events.items():
        count = np.concatenate([[0], np.cumsum(flag)])  # count[t] = events in frames 0..t-1
        result[name] = (count[starts + horizon + 1] - count[starts + 1]) > 0
    result["none"] = ~np.any(np.stack(list(result.values())), axis=0)
    return result


def rollout_position_error(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-rollout position error [B]: x/y distance averaged over both players."""
    return np.linalg.norm(predicted[..., 0:2] - target[..., 0:2], axis=-1).mean(axis=-1)


def field_errors(predicted: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Per-field mean absolute error [12], and exact-match accuracy for whole-number fields."""
    mae = np.abs(predicted - target).mean(axis=tuple(range(predicted.ndim - 1)))
    accuracy = {}
    for name in DISCRETE_FIELDS:
        index = FIELDS.index(name)
        guess = np.sign(predicted[..., index]) if name == "facing" else np.round(predicted[..., index])
        accuracy[name] = float((guess == target[..., index]).mean())
    return mae, accuracy  # Melee replays include ~123 frames of frozen entry countdown.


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
                  horizons: tuple[int, ...], delta_scale: torch.Tensor | None = None,
                  kinematic: bool = False, input_next: bool = False) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {horizon: (predicted_state [B,2,12], predicted_action [B,2])}, batched over starts.

    Burn-in uses real states and action states. The rollout then feeds back the model's own
    predicted state and predicted action state, with the real recorded controller inputs.
    With input_next, the input fed alongside frame t is the one recorded at frame t+1 (the input
    that produces the predicted frame); otherwise it is the input recorded at frame t.
    """
    state = torch.from_numpy(replay["state"]).float().to(device)
    controller = torch.from_numpy(replay["input"]).float().to(device)
    action = torch.from_numpy(replay["action"]).long().to(device)
    mean, std = mean.to(device), std.to(device)
    scale = delta_scale.to(device) if delta_scale is not None else torch.ones_like(std)
    starts_t = torch.from_numpy(starts).to(device)
    offset = 1 if input_next else 0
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
        hidden = model(burn_state, controller[index + offset], action=action[index], **ids)["hidden"]

    current = (state[starts_t][:, None] - mean) / std  # [B, 1, 2, 12], normalized
    current_action = action[starts_t][:, None]  # [B, 1, 2]
    outputs = {}
    for step in range(1, max(horizons) + 1):
        controller_t = controller[starts_t + step - 1 + offset][:, None]
        output = model(current, controller_t, hidden, action=current_action, **ids)
        hidden = output["hidden"]
        current = step_state(current, output["state_delta"], mean, std, scale, kinematic)
        current_action = output["action_logits"].argmax(dim=-1)
        if step in horizons:
            denormalized = (current * std + mean)[:, 0].cpu().numpy()
            outputs[step] = (denormalized, current_action[:, 0].cpu().numpy())
    return outputs


def evaluate(model, files: list[Path], device: torch.device, mean: torch.Tensor, std: torch.Tensor,
             context: int = 60, starts_per_replay: int = 20, horizons: tuple[int, ...] = (1, 10, 60),
             delta_scale: torch.Tensor | None = None, kinematic: bool = False, input_next: bool = False) -> dict:
    model.eval()
    names = ("model", "copy_last", "constant_velocity")
    position = {name: {h: [] for h in horizons} for name in names}
    action_accuracy = {name: {h: [] for h in horizons} for name in ("model", "copy_last")}
    field_mae = {name: {h: [] for h in horizons} for name in names}
    field_accuracy = {name: {h: [] for h in horizons} for name in names}
    curve_steps = tuple(range(1, max(horizons) + 1))
    curve = {name: {h: [] for h in curve_steps} for name in names}
    event_groups = EVENTS + ("none",)
    # Per-rollout errors, pooled across replays, for the event breakdown.
    event_errors = {name: {h: [] for h in horizons} for name in names}
    event_flags = {h: {event: [] for event in event_groups} for h in horizons}
    rollouts = 0
    evaluated = []

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            replay = {key: data[key].copy() for key in ("state", "input", "action", "character", "stage")}
        starts = start_frames(len(replay["state"]), context, max(horizons), starts_per_replay)
        if len(starts) == 0:
            continue
        rollouts += len(starts)
        evaluated.append(path)

        predicted = model_rollout(model, replay, starts, device, mean, std, context, curve_steps, delta_scale, kinematic,
                                  input_next)
        initial = replay["state"][starts]
        baselines = {
            "copy_last": baseline_rollout(initial, None, copy_last, curve_steps),
            "constant_velocity": baseline_rollout(initial, None, constant_velocity, curve_steps),
        }
        for h in curve_steps:
            target = replay["state"][starts + h]
            curve["model"][h].append(position_error(predicted[h][0], target))
            for name, outputs in baselines.items():
                curve[name][h].append(position_error(outputs[h], target))
        events = frame_events(replay["state"], replay["action"])
        for h in horizons:
            target = replay["state"][starts + h]
            target_action = replay["action"][starts + h]
            states = {"model": predicted[h][0], **{name: outputs[h] for name, outputs in baselines.items()}}
            for name, predicted_state in states.items():
                position[name][h].append(position_error(predicted_state, target))
                mae, accuracy = field_errors(predicted_state, target)
                field_mae[name][h].append(mae)
                field_accuracy[name][h].append(accuracy)
                event_errors[name][h].append(rollout_position_error(predicted_state, target))
            for event, flag in window_events(events, starts, h).items():
                event_flags[h][event].append(flag)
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
        summary[name]["field_mae"] = {
            str(h): dict(zip(FIELDS, np.mean(field_mae[name][h], axis=0).tolist())) if field_mae[name][h] else None
            for h in horizons
        }
        summary[name]["field_accuracy"] = {
            str(h): {f: mean_of([row[f] for row in field_accuracy[name][h]]) for f in DISCRETE_FIELDS}
            for h in horizons
        }
    summary["uplift"] = position_uplift(summary, horizons)
    summary["field_uplift_vs_best_baseline"] = field_uplift(summary, horizons)
    summary["position_error_curve"] = {
        name: [mean_of(curve[name][h]) for h in curve_steps] for name in names
    }
    summary["events"] = event_breakdown(event_errors, event_flags, horizons, event_groups) if rollouts else {}
    # Per-replay values (one per evaluated replay, same order for every model), for bootstrap
    # confidence intervals and paired comparisons in src/stats.py.
    summary["per_replay"] = {
        "position_error": {name: {str(h): [float(v) for v in position[name][h]] for h in horizons} for name in names},
        "action_accuracy": {name: {str(h): action_accuracy[name][h] for h in horizons} for name in action_accuracy},
        "field_mae": {name: {str(h): np.round(np.asarray(field_mae[name][h]), 5).tolist() for h in horizons}
                      for name in names},
        "replay": [path.stem for path in evaluated],
    }
    return summary


def event_breakdown(event_errors: dict, event_flags: dict, horizons, event_groups) -> dict:
    """Position error per event type: rollouts whose window contains that event vs none."""
    result = {}
    for event in event_groups:
        result[event] = {}
        for h in horizons:
            flag = np.concatenate(event_flags[h][event])
            row = {"rollouts": int(flag.sum())}
            for name in event_errors:
                errors = np.concatenate(event_errors[name][h])[flag]
                row[name] = float(errors.mean()) if len(errors) else None
            baselines = [row[b] for b in ("copy_last", "constant_velocity") if row[b] is not None]
            row["uplift_vs_best_baseline"] = uplift(min(baselines), row["model"]) if baselines else None
            result[event][str(h)] = row
    return result


def field_uplift(summary: dict, horizons: tuple[int, ...]) -> dict:
    """Per-field MAE uplift of the model versus the better baseline for that field and horizon."""
    result = {}
    for h in map(str, horizons):
        if summary["model"]["field_mae"][h] is None:
            result[h] = None
            continue
        result[h] = {}
        for field in FIELDS:
            best = min(summary[b]["field_mae"][h][field] for b in ("copy_last", "constant_velocity"))
            result[h][field] = uplift(best, summary["model"]["field_mae"][h][field])
    return result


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
    parser.add_argument("--delta-norm", action="store_true",
                        help="Checkpoint was trained with --delta-norm (only needed for checkpoints without target_config)")
    parser.add_argument("--output", type=Path, help="Defaults to <runs>/eval.json")
    args = parser.parse_args()

    stats = json.loads((args.runs / "stats.json").read_text())
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    target_config = checkpoint.get("target_config", {"delta_norm": args.delta_norm, "kinematic": False})
    delta_scale = None
    if target_config["delta_norm"]:
        delta_scale = torch.tensor(stats["delta_std"], dtype=torch.float32)
    model = MeleeWorldModel(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model"])

    files = discover_split_files(args.processed, args.split)[: args.max_replays]
    summary = evaluate(model, files, device, mean, std, args.context, args.starts_per_replay,
                       delta_scale=delta_scale, kinematic=target_config["kinematic"],
                       input_next=target_config.get("input_next", False))
    summary["checkpoint"] = str(args.checkpoint)
    summary["checkpoint_epoch"] = checkpoint.get("epoch")
    summary["model_config"] = checkpoint.get("model_config", {})
    summary["target_config"] = target_config
    summary["split"] = args.split

    output = args.output or args.runs / "eval.json"
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
