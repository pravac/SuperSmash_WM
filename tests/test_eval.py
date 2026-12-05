import numpy as np

from src.baselines import copy_last, position_error


def test_copy_baseline_and_position_error_smoke():
    state = np.zeros((2, 2, 12), dtype=np.float32)
    target = state.copy()
    target[1, 0, 0:2] = (3.0, 4.0)

    predicted = copy_last(state[0:1].copy())
    assert position_error(predicted, target[1:2]) == 2.5
