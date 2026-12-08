"""World models for two-player frame prediction: a GRU core or a causal transformer core.

Both cores share the same inputs and output heads, so they can be compared directly.

Inputs per frame: both players' normalized continuous state and controller inputs. With
`embed=True`, each player's action state and character, and the stage, are also given as
learned embeddings (a small trainable vector per ID).

The `hidden` value passed between calls is the core's memory:
- GRU: its hidden state, shape [layers, batch, hidden_size].
- Transformer: the per-frame features seen so far, shape [batch, frames, d_model]. Each step
  attends over all of them, capped at `max_context` frames.
"""

from __future__ import annotations

import torch
from torch import nn

ACTION_CLASSES = 525
CHARACTER_CLASSES = 64
STAGE_CLASSES = 64


class MeleeWorldModel(nn.Module):
    """Predict next-state deltas and next action state for both players."""

    def __init__(
        self,
        state_size: int = 12,
        input_size: int = 12,
        action_classes: int = ACTION_CLASSES,
        hidden_size: int = 256,
        core: str = "gru",
        embed: bool = False,
        action_embed_size: int = 32,
        character_embed_size: int = 16,
        stage_embed_size: int = 8,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        max_context: int = 120,
    ) -> None:
        super().__init__()
        self.state_size = state_size
        self.core = core
        self.embed = embed
        self.max_context = max_context

        per_player = state_size + input_size
        frame_features = 2 * per_player
        if embed:
            self.action_embedding = nn.Embedding(action_classes, action_embed_size)
            self.character_embedding = nn.Embedding(CHARACTER_CLASSES, character_embed_size)
            self.stage_embedding = nn.Embedding(STAGE_CLASSES, stage_embed_size)
            frame_features += 2 * (action_embed_size + character_embed_size) + stage_embed_size

        if core == "gru":
            self.gru = nn.GRU(frame_features, hidden_size, num_layers=2, batch_first=True)
        elif core == "transformer":
            self.input_projection = nn.Linear(frame_features, hidden_size)
            self.position_embedding = nn.Embedding(max_context, hidden_size)
            layer = nn.TransformerEncoderLayer(
                hidden_size, transformer_heads, dim_feedforward=hidden_size,
                dropout=0.0, batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, transformer_layers, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(hidden_size)
        else:
            raise ValueError(f"Unknown core: {core}")

        self.delta_head = nn.Linear(hidden_size, 2 * state_size)
        self.action_head = nn.Linear(hidden_size, 2 * action_classes)

    def frame_features(self, state, controller, action=None, character=None, stage=None):
        """Flatten both players' inputs into one feature vector per frame: [batch, frames, features]."""
        batch, frames = state.shape[:2]
        parts = [torch.cat([state, controller], dim=-1).reshape(batch, frames, -1)]
        if self.embed:
            parts.append(self.action_embedding(action.long()).reshape(batch, frames, -1))
            per_replay = torch.cat([
                self.character_embedding(character.long()).reshape(batch, -1),
                self.stage_embedding(stage.long().reshape(batch)),
            ], dim=-1)
            parts.append(per_replay[:, None, :].expand(batch, frames, -1))
        return torch.cat(parts, dim=-1)

    def run_transformer(self, features, hidden):
        """Causal attention over cached past frames plus the new ones."""
        new_frames = features.shape[1]
        tokens = self.input_projection(features)
        if hidden is not None:
            tokens = torch.cat([hidden, tokens], dim=1)
        tokens = tokens[:, -self.max_context:]
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=tokens.device)
        output = self.transformer(tokens + self.position_embedding(positions), mask=mask, is_causal=True)
        return self.final_norm(output[:, -new_frames:]), tokens

    def forward(self, state, controller, hidden=None, action=None, character=None, stage=None):
        batch, frames, players, state_fields = state.shape
        features = self.frame_features(state, controller, action, character, stage)
        if self.core == "gru":
            output, hidden = self.gru(features, hidden)
        else:
            output, hidden = self.run_transformer(features, hidden)
        delta = self.delta_head(output).reshape(batch, frames, players, state_fields)
        action_logits = self.action_head(output).reshape(batch, frames, players, -1)
        return {"state_delta": delta, "action_logits": action_logits, "hidden": hidden}
