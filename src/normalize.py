"""Compute and apply continuous-state normalization statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def safe_mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(values, axis=(0, 1), keepdims=True)
    std = np.nanstd(values, axis=(0, 1), keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def compute_stats(files: list[Path]) -> dict:
    sums = None
    square_sums = None
    counts = None
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            state = data["state"].reshape(-1, 12)
        finite = np.isfinite(state)
        values = np.where(finite, state, 0.0)
        if sums is None:
            sums = values.sum(axis=0)
            square_sums = (values * values).sum(axis=0)
            counts = finite.sum(axis=0)
        else:
            sums += values.sum(axis=0)
            square_sums += (values * values).sum(axis=0)
            counts += finite.sum(axis=0)
    mean = sums / np.maximum(counts, 1)
    variance = square_sums / np.maximum(counts, 1) - mean * mean
    std = np.sqrt(np.maximum(variance, 1e-6))
    std[std < 1e-6] = 1.0
    return {"mean": mean.tolist(), "std": std.tolist(), "count": int(counts.sum())}


def compute_delta_std(files: list[Path], mean: np.ndarray, std: np.ndarray) -> list[float]:
    """Per-field std of frame-to-frame changes in normalized units."""
    square_sums = np.zeros(12)
    counts = np.zeros(12)
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            state = (data["state"] - mean) / std
        delta = np.diff(state, axis=0).reshape(-1, 12)
        finite = np.isfinite(delta)
        square_sums += np.where(finite, delta * delta, 0.0).sum(axis=0)
        counts += finite.sum(axis=0)
    delta_std = np.sqrt(square_sums / np.maximum(counts, 1))
    delta_std[delta_std < 1e-6] = 1.0
    return delta_std.tolist()


def normalize_state(state: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(state), (state - mean) / std, 0.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays"))
    parser.add_argument("--output", type=Path, default=Path("runs/gru_v1/stats.json"))
    args = parser.parse_args()

    files = sorted(args.processed.glob("*.npz"))
    if not files:
        raise RuntimeError("No processed replay files found")
    stats = compute_stats(files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2))
    print(json.dumps({**stats, "mean": "...", "std": "...", "files": len(files)}))


if __name__ == "__main__":
    main()
