"""Teacher-forcing training loop with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SequenceDataset, discover_split_files
from src.model import MeleeWorldModel


def save_checkpoint(path: Path, model, optimizer, epoch: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metrics": metrics,
    }, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays"))
    parser.add_argument("--runs", type=Path, default=Path("runs/gru_v1"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_files = discover_split_files(args.processed, "train")
    val_files = discover_split_files(args.processed, "val")
    if not train_files:
        raise RuntimeError("No processed training replays found")

    train_loader = DataLoader(SequenceDataset(train_files), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(val_files), batch_size=args.batch_size) if val_files else None

    model = MeleeWorldModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss(ignore_index=-1)

    start_epoch = 0
    if args.resume and args.resume.exists():
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed at epoch {start_epoch}")

    args.runs.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            state = batch["state"].to(device)
            controller = batch["input"].to(device)
            next_state = batch["next_state"].to(device)
            next_action = batch["next_action"].to(device)

            output = model(state, controller)
            target_delta = next_state - state
            continuous_loss = mse(output["state_delta"], target_delta)
            logits = output["action_logits"]
            action_loss = ce(logits.reshape(-1, logits.shape[-1]), next_action.reshape(-1))
            loss = continuous_loss + action_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += float(loss)

        metrics = {"epoch": epoch, "train_loss": train_loss / max(1, len(train_loader))}

        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    state = batch["state"].to(device)
                    controller = batch["input"].to(device)
                    next_state = batch["next_state"].to(device)
                    next_action = batch["next_action"].to(device)
                    output = model(state, controller)
                    val_loss += float(mse(output["state_delta"], next_state - state) + ce(
                        output["action_logits"].reshape(-1, output["action_logits"].shape[-1]),
                        next_action.reshape(-1),
                    ))
            metrics["val_loss"] = val_loss / max(1, len(val_loader))

        print(json.dumps(metrics))
        save_checkpoint(args.runs / "latest.pt", model, optimizer, epoch, metrics)
        (args.runs / "metrics.jsonl").open("a").write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    main()
