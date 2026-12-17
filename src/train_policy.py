"""Train or evaluate the behavior-cloning player policy (src/policy.py).

Train:    python -m src.train_policy --processed data/processed/replays_20k --runs runs/policy_20k --stats runs/<world model>/stats.json
Evaluate: python -m src.train_policy --evaluate runs/policy_20k/best.pt --processed ... --split test --output runs/policy_20k/eval_best.json

Evaluation compares the policy's most likely next input with the real one, against copy-last
(repeat the previous frame's input). Players hold inputs for many frames, so copy-last is right on
most frames; the "changed" columns score only frames where the real input changed, which are the
actual decisions.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SequenceDataset, discover_split_files
from src.policy import MeleePolicy, both_perspectives, input_changed, input_matches, policy_loss, sample_controller
from src.train import lr_factor, save_checkpoint


def prepare(batch, device, mean, std, delay: int = 1):
    view = {key: value.to(device) for key, value in both_perspectives(batch, delay).items()}
    view["state"] = (view["state"] - mean) / std
    return view


def batch_loss(model, view):
    output = model(view["state"], view["action"], view["own_input"], view["character"], view["stage"])
    return policy_loss(output, view["next_own_input"]), output


def evaluate(model, loader, device, mean, std, delay: int = 1) -> dict:
    """Accuracy of the greedy policy and of copy-last, on all frames and on frames where input changed."""
    totals: dict[str, dict[str, float]] = {"policy": {}, "copy_last": {}, "policy_changed": {}, "copy_last_changed": {}}
    frames = changed_frames = 0
    loss_sum = 0.0
    batches = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            view = prepare(batch, device, mean, std, delay)
            loss, output = batch_loss(model, view)
            loss_sum += float(loss)
            batches += 1
            target = view["next_own_input"]
            changed = input_changed(view["own_input"], target)
            frames += changed.numel()
            changed_frames += int(changed.sum())
            for name, predicted in (("policy", sample_controller(output, temperature=0)), ("copy_last", view["own_input"])):
                for part, match in input_matches(predicted, target).items():
                    totals[name][part] = totals[name].get(part, 0.0) + float(match.sum())
                    totals[f"{name}_changed"][part] = totals[f"{name}_changed"].get(part, 0.0) + float((match & changed).sum())
    summary = {"loss": loss_sum / max(1, batches), "frames": frames, "changed_frames": changed_frames,
               "changed_fraction": changed_frames / max(1, frames)}
    for name, parts in totals.items():
        denominator = changed_frames if name.endswith("changed") else frames
        summary[name] = {part: count / max(1, denominator) for part, count in parts.items()}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--runs", type=Path, default=Path("runs/policy"))
    parser.add_argument("--stats", type=Path, help="Normalization stats.json to copy into the run (e.g. a world model's)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64, help="Replay windows per batch; each is used from both players' view")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--delay", type=int, default=1, help="Reaction delay: state at t predicts the input of frame t+delay")
    parser.add_argument("--action-classes", type=int, default=1024)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--evaluate", type=Path, help="Evaluate this checkpoint instead of training")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-replays", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.evaluate:
        checkpoint = torch.load(args.evaluate, map_location=device, weights_only=True)
        stats = json.loads((args.evaluate.parent / "stats.json").read_text())
        mean = torch.tensor(stats["mean"], device=device)
        std = torch.tensor(stats["std"], device=device)
        model = MeleePolicy(**checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model"])
        delay = (checkpoint.get("target_config") or {}).get("delay", 1)
        files = discover_split_files(args.processed, args.split)[:args.max_replays]
        summary = evaluate(model, DataLoader(SequenceDataset(files, sequence_length=120 + delay - 1), batch_size=args.batch_size),
                           device, mean, std, delay)
        summary.update({"checkpoint": str(args.evaluate), "split": args.split, "replays": len(files)})
        text = json.dumps(summary, indent=2)
        if args.output:
            args.output.write_text(text)
        print(text)
        return

    args.runs.mkdir(parents=True, exist_ok=True)
    stats_path = args.runs / "stats.json"
    if not stats_path.exists():
        if not args.stats:
            raise SystemExit("Pass --stats (normalization stats.json) for a new run")
        shutil.copy(args.stats, stats_path)
    stats = json.loads(stats_path.read_text())
    mean = torch.tensor(stats["mean"], device=device)
    std = torch.tensor(stats["std"], device=device)
    (args.runs / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    length = 120 + args.delay - 1  # every window keeps 120 usable frames
    train_loader = DataLoader(SequenceDataset(discover_split_files(args.processed, "train"), sequence_length=length,
                                              window_stride=length), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(discover_split_files(args.processed, "val"), sequence_length=length,
                                            window_stride=length), batch_size=args.batch_size)
    model_config = {"hidden_size": args.hidden_size, "action_classes": args.action_classes, "layers": args.layers}
    target_config = {"delay": args.delay}
    model = MeleePolicy(**model_config).to(device)
    print(json.dumps({"model_config": model_config, "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = args.epochs * min(len(train_loader), args.max_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total_steps, "cosine"))

    start_epoch, best_val = 0, float("inf")
    if args.resume and args.resume.exists():
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, best_val = checkpoint["epoch"] + 1, checkpoint["best_val"]
        print(f"Resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        for batch_index, batch in enumerate(train_loader, start=1):
            loss, _ = batch_loss(model, prepare(batch, device, mean, std, args.delay))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            train_loss += float(loss.detach())
            if batch_index % 10 == 0:
                print(json.dumps({"epoch": epoch, "batch": batch_index, "loss": float(loss.detach())}), flush=True)
            if args.max_batches and batch_index >= args.max_batches:
                break
        val = evaluate(model, val_loader, device, mean, std, args.delay)
        metrics = {"epoch": epoch, "train_loss": train_loss / max(1, batch_index), "val_loss": val["loss"],
                   "val_exact": val["policy"]["exact"], "val_exact_changed": val["policy_changed"]["exact"],
                   "learning_rate": scheduler.get_last_lr()[0]}
        print(json.dumps(metrics), flush=True)
        if metrics["val_loss"] < best_val:
            best_val = metrics["val_loss"]
            save_checkpoint(args.runs / "best.pt", model, optimizer, epoch, metrics, best_val, model_config, target_config,
                            scheduler)
        save_checkpoint(args.runs / "latest.pt", model, optimizer, epoch, metrics, best_val, model_config, target_config,
                        scheduler)
        with (args.runs / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    main()
