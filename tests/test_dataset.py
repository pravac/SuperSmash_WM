from pathlib import Path

import numpy as np

from src.dataset import SequenceDataset


def test_sequence_dataset_short_replay_is_not_added(tmp_path: Path):
    replay = tmp_path / "short.npz"
    np.savez(replay, state=np.zeros((119, 2, 12), dtype=np.float32), action=np.zeros((119, 2), dtype=np.int32), input=np.zeros((119, 2, 12), dtype=np.float32))

    dataset = SequenceDataset([replay], sequence_length=120)
    assert len(dataset) == 0


def test_sequence_dataset_exact_window(tmp_path: Path):
    replay = tmp_path / "exact.npz"
    np.savez(replay, state=np.zeros((121, 2, 12), dtype=np.float32), action=np.zeros((121, 2), dtype=np.int32), input=np.zeros((121, 2, 12), dtype=np.float32))

    dataset = SequenceDataset([replay], sequence_length=120)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["state"].shape == (120, 2, 12)
    assert sample["next_state"].shape == (120, 2, 12)
