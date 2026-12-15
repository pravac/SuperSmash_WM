"""Training loop with resumable checkpoints.

Each 120-frame window is trained with teacher forcing (the real state is fed at every frame).
With --rollout-steps K, the last K frames are instead predicted open-loop: the model is fed its
own predicted state and action state, and is penalized for the error that accumulates.
"""

from __future__ import annotations

import argparse
import math
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SequenceDataset, discover_split_files
from src.dynamics import next_state as step_state
from src.model import MeleeWorldModel
from src.normalize import compute_delta_std, compute_stats


def save_checkpoint(path: Path, model, optimizer, epoch: int, metrics: dict, best_val: float,
                    model_config: dict, target_config: dict, scheduler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metrics": metrics,
        "best_val": best_val,
        "model_config": model_config,
        "target_config": target_config,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }, path)


def lr_factor(step: int, total_steps: int, schedule: str) -> float:
    """Learning-rate multiplier: 1.0 for constant; warmup then cosine decay to 0.05 for cosine."""
    if schedule == "constant":
        return 1.0
    warmup = max(1, int(0.02 * total_steps))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def smooth_frames(state_raw: torch.Tensor, next_state_raw: torch.Tensor, max_speed: float | None) -> torch.Tensor:
    """[batch, frames] mask: True where no player moves more than max_speed units in a frame.

    Respawns teleport a character 200-300 units in one frame (normal movement stays under ~12).
    Those frames cannot be predicted from the state and would dominate the squared error.
    """
    if max_speed is None:
        return torch.ones(state_raw.shape[:2], dtype=torch.bool, device=state_raw.device)
    speed = torch.linalg.vector_norm(state_raw[..., 2:4], dim=-1)
    next_speed = torch.linalg.vector_norm(next_state_raw[..., 2:4], dim=-1)
    return ((speed <= max_speed) & (next_speed <= max_speed)).all(dim=-1)


def masked_mse(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over frames where mask [batch, frames] is True."""
    squared = (predicted - target).pow(2).mean(dim=(-2, -1))  # [batch, frames]
    weight = mask.float()
    return (squared * weight).sum() / weight.sum().clamp(min=1.0)


def masked_huber(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Huber loss over frames where mask is True: squared for errors under 1, linear above, so one
    runaway rollout cannot dominate the gradient."""
    loss = nn.functional.smooth_l1_loss(predicted, target, reduction="none").mean(dim=(-2, -1))
    weight = mask.float()
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


def sequence_loss(model, batch, device, mean, std, delta_scale, kinematic: bool, rollout_steps: int,
                  rollout_weight: float, max_speed: float | None = None, rollout_huber: bool = False,
                  state_clamp: float | None = None, teacher_weight: float = 1.0,
                  input_next: bool = False) -> torch.Tensor:
    """Teacher-forced loss on the window, plus open-loop rollout loss on its last `rollout_steps` frames.

    With rollout_steps=0 this is exactly the original objective: MSE on (scaled) state changes plus
    cross entropy on the next action state. With max_speed set, teleport frames are left out of the
    state loss; in the rollout, every step after a teleport is left out too. rollout_huber uses Huber
    instead of squared error for rollout steps, and state_clamp bounds the fed-back normalized state.
    input_next feeds the input recorded at frame t+1 (the one that produces frame t+1) instead of
    the input recorded at frame t; Melee applies an input within the frame it is read.
    """
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    state_raw = batch["state"].to(device)
    next_state_raw = batch["next_state"].to(device)
    smooth = smooth_frames(state_raw, next_state_raw, max_speed)
    state = (state_raw - mean) / std
    next_state = (next_state_raw - mean) / std
    controller = batch["next_input" if input_next else "input"].to(device)
    action = batch["action"].to(device)
    next_action = batch["next_action"].to(device).long()
    ids = {"character": batch["character"].to(device), "stage": batch["stage"].to(device)}

    def action_loss(logits, target):
        return ce(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))

    context = state.shape[1] - rollout_steps
    output = model(state[:, :context], controller[:, :context], action=action[:, :context], **ids)
    predicted = step_state(state[:, :context], output["state_delta"], mean, std, delta_scale, kinematic)
    loss = teacher_weight * masked_mse((predicted - state[:, :context]) / delta_scale,
                                       (next_state[:, :context] - state[:, :context]) / delta_scale, smooth[:, :context])
    loss = loss + action_loss(output["action_logits"], next_action[:, :context])
    if "aux_loss" in output:  # RSSM KL term
        loss = loss + output["aux_loss"]
    if rollout_steps == 0:
        return loss

    hidden = output["hidden"]
    current = state[:, context:context + 1]
    current_action = action[:, context:context + 1]
    rollout_loss = 0.0
    still_smooth = torch.cumprod(smooth[:, context:].float(), dim=1).bool()  # False from first teleport on
    for step in range(rollout_steps):
        frame = context + step
        output = model(current, controller[:, frame:frame + 1], hidden, action=current_action, **ids)
        hidden = output["hidden"]
        current = step_state(current, output["state_delta"], mean, std, delta_scale, kinematic)
        if state_clamp is not None:
            current = current.clamp(-state_clamp, state_clamp)
        target = next_state[:, frame:frame + 1]
        state_loss = masked_huber if rollout_huber else masked_mse
        rollout_loss = rollout_loss + state_loss(current / delta_scale, target / delta_scale,
                                                 still_smooth[:, step:step + 1])
        rollout_loss = rollout_loss + action_loss(output["action_logits"], next_action[:, frame:frame + 1])
        if "aux_loss" in output:
            rollout_loss = rollout_loss + output["aux_loss"]
        current_action = output["action_logits"].argmax(dim=-1)
    return loss + rollout_weight * rollout_loss / rollout_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays"))
    parser.add_argument("--runs", type=Path, default=Path("runs/gru_v1"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path,
                        help="Start from this checkpoint's weights (fresh optimizer, schedule and epoch count); "
                             "uses its run's stats.json so the normalization matches")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--delta-norm", action="store_true",
                        help="Scale each state-delta target by its own std so every field weighs equally in the loss")
    parser.add_argument("--core", choices=("gru", "transformer", "mlp", "rssm"), default="gru")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--action-classes", type=int, default=1024,
                        help="Action-state vocabulary size; character-specific states (e.g. Kirby copy abilities) exceed 524")
    parser.add_argument("--embed", action="store_true",
                        help="Give the model learned embeddings of action state, character, and stage")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--kinematic", action="store_true",
                        help="Derive next position from predicted next velocity (starts at constant-velocity)")
    parser.add_argument("--rollout-steps", type=int, default=0,
                        help="Predict the last K frames of each window open-loop and penalize accumulated error")
    parser.add_argument("--rollout-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, help="Clip gradient norm to this value")
    parser.add_argument("--rollout-huber", action="store_true", help="Huber instead of MSE on rollout steps")
    parser.add_argument("--teacher-weight", type=float, default=1.0,
                        help="Weight of the one-step (teacher-forced) state loss relative to action and rollout losses")
    parser.add_argument("--state-clamp", type=float,
                        help="Clamp the fed-back normalized state to +/- this many std during rollout training")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                        help="cosine: linear warmup over the first 2%% of steps, then cosine decay to 5%%")
    parser.add_argument("--sequence-length", type=int, default=120,
                        help="Frames per training window (the first sequence-length minus rollout-steps are teacher-forced context)")
    parser.add_argument("--input-next", action="store_true",
                        help="Feed the input that produces the predicted frame (recorded at t+1) instead of the one at t")
    parser.add_argument("--max-speed", type=float,
                        help="Leave frames where a player moves farther than this (respawn teleports) out of the state loss")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_files = discover_split_files(args.processed, "train")
    val_files = discover_split_files(args.processed, "val")
    if not train_files:
        raise RuntimeError("No processed training replays found")

    args.runs.mkdir(parents=True, exist_ok=True)
    stats_path = args.runs / "stats.json"
    if args.init_from and not stats_path.exists():
        args.runs.mkdir(parents=True, exist_ok=True)
        stats_path.write_text((args.init_from.parent / "stats.json").read_text())
    if not stats_path.exists():
        stats_path.write_text(json.dumps(compute_stats(train_files), indent=2))
        print(f"Computed train-split normalization stats -> {stats_path}")
    stats = json.loads(stats_path.read_text())
    if args.delta_norm and "delta_std" not in stats:
        stats["delta_std"] = compute_delta_std(train_files, np.asarray(stats["mean"]), np.asarray(stats["std"]))
        stats_path.write_text(json.dumps(stats, indent=2))
    # Model outputs delta / delta_scale; 1.0 reproduces the original equal-weight objective.
    delta_scale = torch.tensor(stats["delta_std"] if args.delta_norm else [1.0] * 12, dtype=torch.float32)
    (args.runs / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    mean = torch.tensor(stats["mean"], dtype=torch.float32).to(device)
    std = torch.tensor(stats["std"], dtype=torch.float32).to(device)
    delta_scale = delta_scale.to(device)

    windows = {"sequence_length": args.sequence_length, "window_stride": args.sequence_length}
    train_loader = DataLoader(SequenceDataset(train_files, **windows), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(val_files, **windows), batch_size=args.batch_size) if val_files else None

    largest_action = max(
        int(replay["action"].max())
        for dataset in (train_loader.dataset, *( [val_loader.dataset] if val_loader else []))
        for replay in dataset.cache.values() if len(replay["action"])
    )
    if largest_action >= args.action_classes:
        raise SystemExit(f"Action state {largest_action} does not fit --action-classes {args.action_classes}")
    model_config = {"core": args.core, "embed": args.embed, "hidden_size": args.hidden_size,
                    "action_classes": args.action_classes}
    target_config = {"delta_norm": args.delta_norm, "kinematic": args.kinematic, "input_next": args.input_next}
    model = MeleeWorldModel(**model_config).to(device)
    print(json.dumps({"model_config": model_config, "target_config": target_config,
                      "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_args = (device, mean, std, delta_scale, args.kinematic, args.rollout_steps, args.rollout_weight,
                 args.max_speed, args.rollout_huber, args.state_clamp,
                 args.teacher_weight, args.input_next)

    total_steps = args.epochs * min(len(train_loader), args.max_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total_steps, args.lr_schedule))
    skipped_batches = 0

    start_epoch = 0
    best_val = float("inf")
    if args.init_from and not (args.resume and args.resume.exists()):
        model.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=True)["model"])
        print(f"Initialized from {args.init_from}")
    if args.resume and args.resume.exists():
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scheduler"):
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint.get("best_val", checkpoint["metrics"].get("val_loss", float("inf")))
        print(f"Resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        for batch_index, batch in enumerate(train_loader, start=1):
            loss = sequence_loss(model, batch, *loss_args)
            if not torch.isfinite(loss):
                skipped_batches += 1
                print(json.dumps({"epoch": epoch, "batch": batch_index, "skipped_non_finite_loss": skipped_batches}), flush=True)
                continue

            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            train_loss += float(loss.detach())
            if batch_index % 10 == 0:
                print(json.dumps({"epoch": epoch, "batch": batch_index, "loss": float(loss.detach())}), flush=True)
            if args.max_batches and batch_index >= args.max_batches:
                break

        metrics = {"epoch": epoch, "train_loss": train_loss / max(1, batch_index),
                   "learning_rate": scheduler.get_last_lr()[0], "skipped_batches": skipped_batches}

        if val_loader:
            model.eval()
            val_loss = 0.0
            val_batch_count = 0
            with torch.no_grad():
                for batch in val_loader:
                    val_batch_count += 1
                    val_loss += float(sequence_loss(model, batch, *loss_args))
            metrics["val_loss"] = val_loss / val_batch_count

        print(json.dumps(metrics))
        current_val = metrics.get("val_loss", metrics["train_loss"])
        if current_val < best_val:
            best_val = current_val
            save_checkpoint(args.runs / "best.pt", model, optimizer, epoch, metrics, best_val, model_config, target_config, scheduler)
        save_checkpoint(args.runs / "latest.pt", model, optimizer, epoch, metrics, best_val, model_config, target_config, scheduler)
        with (args.runs / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    main()
