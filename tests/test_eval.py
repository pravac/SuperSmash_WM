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
        character=np.asarray([2, 20], dtype=np.int16),
        stage=np.asarray([31], dtype=np.int16),
    )
    for config in ({}, {"embed": True}, {"core": "transformer", "embed": True}):
        model = MeleeWorldModel(hidden_size=16, **config)
        summary = evaluate(model, [path], torch.device("cpu"), torch.zeros(12), torch.ones(12),
                           context=30, starts_per_replay=5)
        assert summary["rollouts"] == 5
        for name in ("model", "copy_last", "constant_velocity"):
            assert set(summary[name]["position_error"]) == {"1", "10", "60"}
            assert len(summary[name]["field_mae"]["10"]) == 12


def test_uplift_sign_and_best_baseline():
    from src.eval import position_uplift, uplift

    assert uplift(10.0, 5.0) == 50.0
    assert uplift(10.0, 15.0) == -50.0
    summary = {
        "model": {"position_error": {"1": 1.0}},
        "copy_last": {"position_error": {"1": 2.0}},
        "constant_velocity": {"position_error": {"1": 0.5}},
    }
    result = position_uplift(summary, (1,))
    assert result["vs_copy_last"]["1"] == 50.0
    assert result["vs_best_baseline"]["1"] == -100.0


def test_field_errors_mae_and_discrete_accuracy():
    from src.eval import FIELDS, field_errors

    target = np.zeros((2, 2, 12), dtype=np.float32)
    target[..., FIELDS.index("facing")] = 1.0
    target[..., FIELDS.index("stocks")] = 4.0
    predicted = target.copy()
    predicted[..., FIELDS.index("percent")] += 3.0
    predicted[..., FIELDS.index("facing")] = 0.2   # right sign -> correct
    predicted[..., FIELDS.index("stocks")] = 3.4   # rounds to 3 -> wrong

    mae, accuracy = field_errors(predicted, target)
    assert mae[FIELDS.index("percent")] == 3.0
    assert accuracy["facing"] == 1.0
    assert accuracy["stocks"] == 0.0
    assert accuracy["airborne"] == 1.0


def test_uplift_is_none_when_reference_error_is_zero():
    from src.compare import percent
    from src.eval import uplift

    assert uplift(0.0, 1.0) is None
    assert percent(None) == "n/a"


def test_frame_and_window_events():
    from src.eval import CLIFF_CATCH, FIELDS, frame_events, window_events

    frames = 10
    state = np.zeros((frames, 2, 12), dtype=np.float32)
    action = np.zeros((frames, 2), dtype=np.int32)
    state[4:, 0, FIELDS.index("percent")] = 12.0       # hit at frame 4
    state[:6, 1, FIELDS.index("airborne")] = 1.0      # landing at frame 6
    action[8:, 1] = CLIFF_CATCH                         # ledge grab at frame 8

    events = frame_events(state, action)
    assert np.flatnonzero(events["hit"]).tolist() == [4]
    assert np.flatnonzero(events["landing"]).tolist() == [6]
    assert np.flatnonzero(events["ledge_grab"]).tolist() == [8]
    assert not events["respawn"].any()

    windows = window_events(events, np.asarray([0, 4, 6]), horizon=2)
    assert windows["hit"].tolist() == [False, False, False]  # frame 4 is the start, not inside 5..6
    assert windows["landing"].tolist() == [False, True, False]
    assert windows["ledge_grab"].tolist() == [False, False, True]
    assert windows["none"].tolist() == [True, False, False]
