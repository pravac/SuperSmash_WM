"""Teacher-forcing training loop with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SequenceDataset, discover_split_files
from src.model import MeleeWorldModel
from src.normalize import compute_delta_std, compute_stats


def save_checkpoint(path: Path, model, optimizer, epoch: int, metrics: dict, best_val: float,
                    model_config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metrics": metrics,
        "best_val": best_val,
        "model_config": model_config,
    }, path)


def model_inputs(batch, device) -> dict:
    """Categorical inputs for the model; ignored unless it was built with embed=True."""
    return {
        "action": batch["action"].to(device),
        "character": batch["character"].to(device),
        "stage": batch["stage"].to(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays"))
    parser.add_argument("--runs", type=Path, default=Path("runs/gru_v1"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--delta-norm", action="store_true",
                        help="Scale each state-delta target by its own std so every field weighs equally in the loss")
    parser.add_argument("--core", choices=("gru", "transformer"), default="gru")
    parser.add_argument("--embed", action="store_true",
                        help="Give the model learned embeddings of action state, character, and stage")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_files = discover_split_files(args.processed, "train")
    val_files = discover_split_files(args.processed, "val")
    if not train_files:
        raise RuntimeError("No processed training replays found")

    args.runs.mkdir(parents=True, exist_ok=True)
    stats_path = args.runs / "stats.json"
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
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)

    train_loader = DataLoader(SequenceDataset(train_files), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(val_files), batch_size=args.batch_size) if val_files else None

    model_config = {"core": args.core, "embed": args.embed}
    model = MeleeWorldModel(**model_config).to(device)
    print(json.dumps({"model_config": model_config,
                      "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss(ignore_index=-1)

    start_epoch = 0
    best_val = float("inf")
    if args.resume and args.resume.exists():
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint.get("best_val", checkpoint["metrics"].get("val_loss", float("inf")))
        print(f"Resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        for batch_index, batch in enumerate(train_loader, start=1):
            state_raw = batch["state"].to(device)
            controller = batch["input"].to(device)
            next_state_raw = batch["next_state"].to(device)
            next_action = batch["next_action"].to(device)

            state = (state_raw - mean.to(device)) / std.to(device)
            next_state = (next_state_raw - mean.to(device)) / std.to(device)
            output = model(state, controller, **model_inputs(batch, device))
            target_delta = (next_state - state) / delta_scale.to(device)
            continuous_loss = mse(output["state_delta"], target_delta)
            logits = output["action_logits"]
            action_loss = ce(logits.reshape(-1, logits.shape[-1]), next_action.reshape(-1).long())
            loss = continuous_loss + action_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach())
            if batch_index % 10 == 0:
                print(json.dumps({"epoch": epoch, "batch": batch_index, "loss": float(loss.detach())}), flush=True)
            if args.max_batches and batch_index >= args.max_batches:
                break

        metrics = {"epoch": epoch, "train_loss": train_loss / max(1, batch_index)}

        if val_loader:
            model.eval()
            val_loss = 0.0
            val_batch_count = 0
            with torch.no_grad():
                for batch in val_loader:
                    val_batch_count += 1
                    state_raw = batch["state"].to(device)
                    controller = batch["input"].to(device)
                    next_state_raw = batch["next_state"].to(device)
                    next_action = batch["next_action"].to(device)

                    state = (state_raw - mean.to(device)) / std.to(device)
                    next_state = (next_state_raw - mean.to(device)) / std.to(device)
                    output = model(state, controller, **model_inputs(batch, device))
                    val_loss += float(mse(output["state_delta"], (next_state - state) / delta_scale.to(device)) + ce(
                        output["action_logits"].reshape(-1, output["action_logits"].shape[-1]),
                        next_action.reshape(-1).long(),
                    ))
            metrics["val_loss"] = val_loss / val_batch_count

        print(json.dumps(metrics))
        current_val = metrics.get("val_loss", metrics["train_loss"])
        if current_val < best_val:
            best_val = current_val
            save_checkpoint(args.runs / "best.pt", model, optimizer, epoch, metrics, best_val, model_config)
        save_checkpoint(args.runs / "latest.pt", model, optimizer, epoch, metrics, best_val, model_config)
        with (args.runs / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    main()
