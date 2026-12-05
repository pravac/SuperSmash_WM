"""Simple baselines for frame prediction and open-loop rollout."""

import numpy as np


def copy_last(current_state: np.ndarray) -> np.ndarray:
    """Predict that every field remains exactly unchanged."""
    return current_state.copy()


def constant_velocity(current_state: np.ndarray) -> np.ndarray:
    """Advance x/y using stored velocity; copy every other field."""
    predicted = current_state.copy()
    predicted[..., 0:2] += predicted[..., 2:4]
    return predicted


def rollout(initial_state: np.ndarray, recorded_inputs: np.ndarray,
            predictor, horizons: tuple[int, ...] = (1, 10, 60)) -> dict[int, np.ndarray]:
    """Open-loop rollout for a horizon; recorded_inputs are accepted for interface consistency."""
    del recorded_inputs
    outputs = {}
    current = initial_state.copy()
    for horizon in range(1, max(horizons) + 1):
        current = predictor(current)
        if horizon in horizons:
            outputs[horizon] = current.copy()
    return outputs


def position_error(predicted: np.ndarray, target: np.ndarray) -> float:
    """Mean Euclidean x/y error across players and frames."""
    return float(np.sqrt(np.sum((predicted[..., 0:2] - target[..., 0:2]) ** 2, axis=-1)).mean())
