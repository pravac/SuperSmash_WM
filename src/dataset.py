"""Replay-level dataset loading and train/validation/test splits."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def replay_split(replay_name: str) -> str:
    """Assign a replay deterministically to one split; never split by frame."""
    digest = hashlib.sha256(replay_name.encode("utf-8")).digest()[0] / 255.0
    if digest < 0.80:
        return "train"
    if digest < 0.90:
        return "val"
    return "test"


def load_replay(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {
            "state": data["state"],
            "action": data["action"],
            "input": data["input"],
            "character": data["character"] if "character" in data else np.zeros(2, np.int16),
            "stage": data["stage"] if "stage" in data else np.zeros(1, np.int16),
        }


class SequenceDataset(Dataset):
    """Return 120-frame windows of state, action, input, and next-frame targets."""

    def __init__(self, files: list[Path], sequence_length: int = 120, window_stride: int = 120,
                 load_workers: int = 32) -> None:
        self.sequence_length = sequence_length
        self.cache: dict[Path, dict[str, np.ndarray]] = {}
        self.windows: list[tuple[Path, int]] = []
        with ThreadPoolExecutor(max_workers=load_workers) as pool:
            loaded = list(pool.map(load_replay, files))
        for path, replay_data in zip(files, loaded):
            frame_count = replay_data["state"].shape[0]
            self.cache[path] = replay_data
            usable_frames = frame_count - 1
            for start in range(0, usable_frames - sequence_length + 1, window_stride):
                self.windows.append((path, start))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path, start = self.windows[index]
        data = self.cache[path]
        stop = start + self.sequence_length

        state = data["state"][start:stop]
        action = data["action"][start:stop]
        controller = data["input"][start:stop]
        next_state = data["state"][start + 1:stop + 1]
        next_action = data["action"][start + 1:stop + 1]
        next_controller = data["input"][start + 1:stop + 1]

        return {
            "state": torch.from_numpy(state),
            "action": torch.from_numpy(action),
            "input": torch.from_numpy(controller),
            "next_state": torch.from_numpy(next_state),
            "next_action": torch.from_numpy(next_action),
            "next_input": torch.from_numpy(next_controller),
            "character": torch.from_numpy(data["character"].astype(np.int64)),
            "stage": torch.from_numpy(data["stage"].astype(np.int64)),
        }


def discover_split_files(processed_dir: str | Path, split: str) -> list[Path]:
    """Processed replays in one split. The parser names each file after its replay
    (`<name>.slp` -> `<name>.npz`), so the split is computed from the filename without opening it."""
    paths = sorted(Path(processed_dir).glob("*.npz"))
    return [path for path in paths if replay_split(path.stem + ".slp") == split]
