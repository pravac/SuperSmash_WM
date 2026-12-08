"""Small GRU world model for two-player frame prediction."""

from __future__ import annotations

import torch
from torch import nn


class MeleeWorldModel(nn.Module):
    """Predict next state and action state for both players."""

    def __init__(
        self,
        state_size: int = 12,
        input_size: int = 12,
        action_classes: int = 525,
        hidden_size: int = 256,
    ) -> None:
        super().__init__()
        self.state_size = state_size
        self.gru = nn.GRU(
            input_size=2 * (state_size + input_size),
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
        )
        self.delta_head = nn.Linear(hidden_size, 2 * state_size)
        self.action_head = nn.Linear(hidden_size, 2 * action_classes)

    def forward(
        self,
        state: torch.Tensor,
        controller: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, frames, players, state_fields = state.shape
        features = torch.cat([state, controller], dim=-1).reshape(
            batch, frames, players * (state_fields + controller.shape[-1])
        )
        output, hidden = self.gru(features, hidden)
        delta = self.delta_head(output)
        action_logits = self.action_head(output).reshape(
            batch, frames, players, -1
        )
        predicted_delta = delta.reshape(batch, frames, players, state_fields)
        return {"state_delta": predicted_delta, "action_logits": action_logits, "hidden": hidden}
