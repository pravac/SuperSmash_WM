"""World models for two-player frame prediction. Cores:
- gru: a 2-layer GRU (the main model).
- transformer: a causal transformer over the last `max_context` frames.
- mlp: a feed-forward network over a fixed window of the last `mlp_window` frames (no long memory).
- rssm: a DreamerV3-style recurrent state-space model: a deterministic GRU state plus a stochastic
  categorical latent (`stoch_groups` x `stoch_classes`), with a prior p(z | h) and a posterior
  q(z | h, frame). It adds a KL loss (returned as `aux_loss`) with DreamerV3's balancing and free bits.

All cores share the same inputs and output heads, so they can be compared directly.

Inputs per frame: both players' normalized continuous state and controller inputs. With
`embed=True`, each player's action state and character, and the stage, are also given as
learned embeddings (a small trainable vector per ID).

The `hidden` value passed between calls is the core's memory:
- GRU: its hidden state, shape [layers, batch, hidden_size].
- Transformer: the per-frame features seen so far, shape [batch, frames, d_model]. Each step
  attends over all of them, capped at `max_context` frames.
- MLP: the last `mlp_window - 1` frames' features, shape [batch, mlp_window - 1, features].
- RSSM: (deterministic state [batch, hidden_size], previous stochastic latent [batch, groups * classes]).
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
        mlp_window: int = 4,
        stoch_groups: int = 16,
        stoch_classes: int = 16,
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
        elif core == "mlp":
            self.mlp_window = mlp_window
            self.mlp = nn.Sequential(nn.Linear(frame_features * mlp_window, hidden_size), nn.SiLU(),
                                     nn.Linear(hidden_size, hidden_size), nn.SiLU(),
                                     nn.Linear(hidden_size, hidden_size), nn.SiLU())
        elif core == "rssm":
            self.stoch_groups, self.stoch_classes = stoch_groups, stoch_classes
            stoch = stoch_groups * stoch_classes
            self.encoder = nn.Sequential(nn.Linear(frame_features, hidden_size), nn.SiLU(),
                                         nn.Linear(hidden_size, hidden_size), nn.SiLU())
            self.prior_net = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, stoch))
            self.posterior_net = nn.Sequential(nn.Linear(2 * hidden_size, hidden_size), nn.SiLU(),
                                               nn.Linear(hidden_size, stoch))
            self.transition_input = nn.Sequential(nn.Linear(stoch + hidden_size, hidden_size), nn.SiLU())
            self.cell = nn.GRUCell(hidden_size, hidden_size)
            self.readout = nn.Sequential(nn.Linear(hidden_size + stoch, hidden_size), nn.SiLU())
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

    def run_mlp(self, features, hidden):
        """Each output sees only the last `mlp_window` frames (zeros before the first frame)."""
        batch, frames, size = features.shape
        if hidden is None:
            hidden = features.new_zeros(batch, self.mlp_window - 1, size)
        frames_all = torch.cat([hidden, features], dim=1)
        windows = frames_all.unfold(1, self.mlp_window, 1)  # [batch, frames, size, window]
        windows = windows.permute(0, 1, 3, 2).reshape(batch, frames, self.mlp_window * size)
        return self.mlp(windows), frames_all[:, -(self.mlp_window - 1):]

    def latent(self, logits):
        """A categorical sample per group with 1% uniform mixing; straight-through gradients.
        In eval mode the most likely class is used, so predictions are deterministic."""
        logits = logits.reshape(*logits.shape[:-1], self.stoch_groups, self.stoch_classes)
        probs = 0.99 * logits.softmax(-1) + 0.01 / self.stoch_classes
        if self.training:
            index = torch.distributions.Categorical(probs=probs).sample()
        else:
            index = probs.argmax(-1)
        one_hot = nn.functional.one_hot(index, self.stoch_classes).float()
        sample = one_hot + probs - probs.detach()
        return sample.flatten(-2), probs

    def run_rssm(self, features, hidden):
        """Posterior q(z_t | h_t, frame_t); outputs read from (h_t, z_t); h_{t+1} = GRU(h_t, [z_t, frame_t])."""
        batch, frames, _ = features.shape
        if hidden is None:
            h = features.new_zeros(batch, self.cell.hidden_size)
        else:
            h = hidden[0]
        embedded = self.encoder(features)
        outputs, kl_terms = [], []
        for t in range(frames):
            prior_probs = self.latent(self.prior_net(h))[1]
            z, post_probs = self.latent(self.posterior_net(torch.cat([h, embedded[:, t]], dim=-1)))
            outputs.append(self.readout(torch.cat([h, z], dim=-1)))
            kl_terms.append((post_probs, prior_probs))
            h = self.cell(self.transition_input(torch.cat([z, embedded[:, t]], dim=-1)), h)
        post = torch.stack([p for p, _ in kl_terms], dim=1)
        prior = torch.stack([q for _, q in kl_terms], dim=1)

        def kl(p, q):  # summed over groups, per frame
            return (p * (p.log() - q.log())).sum(-1).sum(-1)
        free = 1.0  # DreamerV3: free bits of 1 nat; dynamics 0.5, representation 0.1
        dynamics = kl(post.detach(), prior).clamp(min=free).mean()
        representation = kl(post, prior.detach()).clamp(min=free).mean()
        return torch.stack(outputs, dim=1), (h, z), 0.5 * dynamics + 0.1 * representation

    def forward(self, state, controller, hidden=None, action=None, character=None, stage=None):
        batch, frames, players, state_fields = state.shape
        features = self.frame_features(state, controller, action, character, stage)
        aux_loss = None
        if self.core == "gru":
            output, hidden = self.gru(features, hidden)
        elif self.core == "mlp":
            output, hidden = self.run_mlp(features, hidden)
        elif self.core == "rssm":
            output, hidden, aux_loss = self.run_rssm(features, hidden)
        else:
            output, hidden = self.run_transformer(features, hidden)
        delta = self.delta_head(output).reshape(batch, frames, players, state_fields)
        action_logits = self.action_head(output).reshape(batch, frames, players, -1)
        result = {"state_delta": delta, "action_logits": action_logits, "hidden": hidden}
        if aux_loss is not None:
            result["aux_loss"] = aux_loss
        return result
