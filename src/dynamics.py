"""Turn the model's predicted change into the next state (normalized units).

Shared by training and evaluation so both step the state forward the same way.

The parser defines velocity as the change in position between frames:
    velocity[t + 1] = position[t + 1] - position[t]
so position[t + 1] = position[t] + velocity[t + 1] exactly. With `kinematic=True`, the model's
position prediction is replaced by that identity: it predicts the velocity change and position
follows from it. A zero velocity change then reproduces the constant-velocity baseline exactly.
"""

from __future__ import annotations

import torch

POSITION = slice(0, 2)
VELOCITY = slice(2, 4)


def next_state(state: torch.Tensor, model_delta: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
               delta_scale: torch.Tensor, kinematic: bool = False) -> torch.Tensor:
    """Apply the model's output to a normalized state [..., 12] and return the next normalized state."""
    delta = model_delta * delta_scale
    if kinematic:
        next_velocity = (state[..., VELOCITY] + delta[..., VELOCITY]) * std[VELOCITY] + mean[VELOCITY]
        position_delta = next_velocity / std[POSITION]  # position change in normalized units
        delta = torch.cat([position_delta, delta[..., 2:]], dim=-1)
    return state + delta
