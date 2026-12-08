import numpy as np
import torch

from src.eval import GAME_START_FRAME, evaluate, start_frames
from src.model import MeleeWorldModel


def test_start_frames_skip_countdown_and_leave_horizon():
    starts = start_frames(1000, context=60, horizon=60, starts_per_replay=10)
    assert starts.min() >= GAME_START_FRAME
    assert starts.max() + 60 <= 999
    assert len(start_frames(150, context=60, horizon=60, starts_per_replay=10)) == 0


def test_evaluate_smoke(tmp_path):
    rng = np.random.default_rng(0)
    frames = 400
    path = tmp_path / "replay.npz"
    np.savez(
        path,
        state=rng.normal(size=(frames, 2, 12)).astype(np.float32),
        input=rng.normal(size=(frames, 2, 12)).astype(np.float32),
        action=rng.integers(0, 525, size=(frames, 2)).astype(np.int32),
    )
    model = MeleeWorldModel(hidden_size=16)
    summary = evaluate(model, [path], torch.device("cpu"), torch.zeros(12), torch.ones(12),
                       context=30, starts_per_replay=5)
    assert summary["rollouts"] == 5
    for name in ("model", "copy_last", "constant_velocity"):
        assert set(summary[name]["position_error"]) == {"1", "10", "60"}
