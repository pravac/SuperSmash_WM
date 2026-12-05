import numpy as np

from src.baselines import constant_velocity, copy_last, position_error, rollout


def test_copy_last():
    state = np.asarray([[[10.0, 20.0, 1.0, -2.0]]], dtype=np.float32)
    assert np.array_equal(copy_last(state), state)


def test_constant_velocity():
    state = np.asarray([[[10.0, 20.0, 1.0, -2.0]]], dtype=np.float32)
    predicted = constant_velocity(state)
    assert np.allclose(predicted[..., 0:2], [[[11.0, 18.0]]])


def test_position_error():
    predicted = np.asarray([[[0.0, 0.0]]], dtype=np.float32)
    target = np.asarray([[[3.0, 4.0]]], dtype=np.float32)
    assert position_error(predicted, target) == 5.0


def test_rollout_horizons():
    state = np.asarray([[[10.0, 20.0, 1.0, -2.0]]], dtype=np.float32)
    outputs = rollout(state, np.zeros((60, 2, 12)), constant_velocity, horizons=(1, 10, 60))
    assert set(outputs) == {1, 10, 60}
    assert np.allclose(outputs[60][..., 0:2], [[[70.0, -100.0]]])
