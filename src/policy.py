"""Player policy: predict one player's next controller input from the game so far (behavior cloning).

The world model predicts what the game does given both players' inputs. The policy predicts what a
player presses given the game, so it can stand in for an opponent (folding them into the
environment) or start an RL agent from human-like play.

Perspective: the "agent" is always player 0 of the tensors the policy sees. Every replay is used
from both players' points of view by swapping the player axis.

Per frame t the policy sees both players' state and action state up to t, plus its own input at t,
and predicts its own input at t+1. It never sees the opponent's controller.

Targets, from the parser's 12 input values [stick x, stick y, c-stick x, c-stick y, trigger, A, B,
X, Y, Z, L, R]:
- the four stick axes: 17-bin categorical each (bin width 0.125 over [-1, 1])
- trigger: 5-bin categorical over [0, 1]
- seven buttons: independent on/off
"""

from __future__ import annotations

import torch
from torch import nn

from src.model import CHARACTER_CLASSES, STAGE_CLASSES

STICK_AXES = 4
STICK_BINS = 17
TRIGGER_BINS = 5
BUTTONS = 7
BUTTON_NAMES = ("A", "B", "X", "Y", "Z", "L", "R")


def stick_bins(value: torch.Tensor) -> torch.Tensor:
    return torch.round((value.clamp(-1, 1) + 1) * (STICK_BINS - 1) / 2).long()


def trigger_bins(value: torch.Tensor) -> torch.Tensor:
    return torch.round(value.clamp(0, 1) * (TRIGGER_BINS - 1)).long()


def encode_controller(controller: torch.Tensor) -> dict[str, torch.Tensor]:
    """[..., 12] raw input -> discrete targets."""
    return {
        "stick": stick_bins(controller[..., :STICK_AXES]),
        "trigger": trigger_bins(controller[..., STICK_AXES]),
        "buttons": (controller[..., STICK_AXES + 1:] > 0.5).float(),
    }


def decode_controller(stick: torch.Tensor, trigger: torch.Tensor, buttons: torch.Tensor) -> torch.Tensor:
    """Discrete choices -> [..., 12] raw input the world model (or Dolphin) accepts."""
    sticks = stick.float() * 2 / (STICK_BINS - 1) - 1
    trig = trigger.float() / (TRIGGER_BINS - 1)
    return torch.cat([sticks, trig[..., None], buttons.float()], dim=-1)


def as_player(batch: dict[str, torch.Tensor], player: int, delay: int = 1) -> dict[str, torch.Tensor]:
    """Reorder the player axis so `player` is index 0; keep only that player's controller.

    With reaction delay d, the state seen at frame t predicts the input of frame t+d, and the
    "own input" feature is the input of frame t+d-1 (the policy's previous decision). d=1 is the
    undelayed policy (state at t -> input at t+1). Windows lose d-1 frames at the end.
    """
    order = [player, 1 - player]
    frames = batch["state"].shape[1] - (delay - 1)
    return {
        "state": batch["state"][:, :frames, order],
        "action": batch["action"][:, :frames, order],
        "character": batch["character"][:, order],
        "stage": batch["stage"],
        "own_input": batch["input"][:, delay - 1:, player],
        "next_own_input": batch["next_input"][:, delay - 1:, player],
    }


def both_perspectives(batch: dict[str, torch.Tensor], delay: int = 1) -> dict[str, torch.Tensor]:
    views = [as_player(batch, 0, delay), as_player(batch, 1, delay)]
    return {key: torch.cat([views[0][key], views[1][key]]) for key in views[0]}


class MeleePolicy(nn.Module):
    """GRU over (both players' state + action embeddings, own previous input) -> next own input."""

    def __init__(self, state_size: int = 12, input_size: int = 12, action_classes: int = 1024,
                 hidden_size: int = 256, layers: int = 2, action_embed_size: int = 32,
                 character_embed_size: int = 16, stage_embed_size: int = 8) -> None:
        super().__init__()
        self.delay = 1  # reaction delay in frames; set from the checkpoint by load_policy
        self.action_embedding = nn.Embedding(action_classes, action_embed_size)
        self.character_embedding = nn.Embedding(CHARACTER_CLASSES, character_embed_size)
        self.stage_embedding = nn.Embedding(STAGE_CLASSES, stage_embed_size)
        features = 2 * (state_size + action_embed_size + character_embed_size) + input_size + stage_embed_size
        self.gru = nn.GRU(features, hidden_size, num_layers=layers, batch_first=True)
        self.stick_head = nn.Linear(hidden_size, STICK_AXES * STICK_BINS)
        self.trigger_head = nn.Linear(hidden_size, TRIGGER_BINS)
        self.button_head = nn.Linear(hidden_size, BUTTONS)

    def forward(self, state, action, own_input, character, stage, hidden=None):
        """state [B,T,2,12] normalized, action [B,T,2], own_input [B,T,12], character [B,2], stage [B,1]."""
        batch, frames = state.shape[:2]
        per_replay = torch.cat([
            self.character_embedding(character.long()).reshape(batch, -1),
            self.stage_embedding(stage.long().reshape(batch)),
        ], dim=-1)
        features = torch.cat([
            state.reshape(batch, frames, -1),
            self.action_embedding(action.long()).reshape(batch, frames, -1),
            own_input,
            per_replay[:, None, :].expand(batch, frames, -1),
        ], dim=-1)
        output, hidden = self.gru(features, hidden)
        return {
            "stick_logits": self.stick_head(output).reshape(batch, frames, STICK_AXES, STICK_BINS),
            "trigger_logits": self.trigger_head(output),
            "button_logits": self.button_head(output),
            "hidden": hidden,
            "features": output,
        }


def policy_loss(output: dict[str, torch.Tensor], target_input: torch.Tensor) -> torch.Tensor:
    """Cross entropy on stick and trigger bins plus binary cross entropy on buttons."""
    target = encode_controller(target_input)
    stick = nn.functional.cross_entropy(output["stick_logits"].reshape(-1, STICK_BINS), target["stick"].reshape(-1))
    trigger = nn.functional.cross_entropy(output["trigger_logits"].reshape(-1, TRIGGER_BINS), target["trigger"].reshape(-1))
    buttons = nn.functional.binary_cross_entropy_with_logits(output["button_logits"], target["buttons"])
    return stick + trigger + BUTTONS * buttons


def sample_controller(output: dict[str, torch.Tensor], temperature: float = 1.0) -> torch.Tensor:
    """Sample one input per frame from the policy; temperature 0 takes the most likely choice."""
    if temperature == 0:
        stick = output["stick_logits"].argmax(-1)
        trigger = output["trigger_logits"].argmax(-1)
        buttons = output["button_logits"] > 0
    else:
        stick = torch.distributions.Categorical(logits=output["stick_logits"] / temperature).sample()
        trigger = torch.distributions.Categorical(logits=output["trigger_logits"] / temperature).sample()
        buttons = torch.bernoulli(torch.sigmoid(output["button_logits"] / temperature))
    return decode_controller(stick, trigger, buttons)


def log_prob(output: dict[str, torch.Tensor], controller: torch.Tensor) -> torch.Tensor:
    """Log-probability [..] of a raw input under the policy (sum over sticks, trigger and buttons)."""
    target = encode_controller(controller)
    stick = torch.distributions.Categorical(logits=output["stick_logits"]).log_prob(target["stick"]).sum(-1)
    trigger = torch.distributions.Categorical(logits=output["trigger_logits"]).log_prob(target["trigger"])
    buttons = -nn.functional.binary_cross_entropy_with_logits(
        output["button_logits"], target["buttons"], reduction="none").sum(-1)
    return stick + trigger + buttons


def kl_divergence(p: dict[str, torch.Tensor], q: dict[str, torch.Tensor]) -> torch.Tensor:
    """KL(p || q) per frame between two policies' input distributions."""
    def categorical(p_logits, q_logits):
        p_log, q_log = p_logits.log_softmax(-1), q_logits.log_softmax(-1)
        return (p_log.exp() * (p_log - q_log)).sum(-1)
    p_on, q_on = torch.sigmoid(p["button_logits"]), torch.sigmoid(q["button_logits"])
    eps = 1e-6
    buttons = (p_on * ((p_on + eps) / (q_on + eps)).log()
               + (1 - p_on) * ((1 - p_on + eps) / (1 - q_on + eps)).log()).sum(-1)
    return categorical(p["stick_logits"], q["stick_logits"]).sum(-1) + categorical(
        p["trigger_logits"], q["trigger_logits"]) + buttons


def input_matches(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-frame booleans [..]: which parts of a predicted raw input match the target after binning."""
    p, t = encode_controller(predicted), encode_controller(target)
    matches = {
        "main_stick": (p["stick"][..., :2] == t["stick"][..., :2]).all(-1),
        "c_stick": (p["stick"][..., 2:] == t["stick"][..., 2:]).all(-1),
        "trigger": p["trigger"] == t["trigger"],
    }
    for index, name in enumerate(BUTTON_NAMES):
        matches[name] = p["buttons"][..., index] == t["buttons"][..., index]
    matches["all_buttons"] = (p["buttons"] == t["buttons"]).all(-1)
    matches["exact"] = matches["main_stick"] & matches["c_stick"] & matches["trigger"] & matches["all_buttons"]
    return matches


def input_changed(previous: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Frames where the player's binned input differs from the frame before (a decision point)."""
    return ~input_matches(previous, target)["exact"]
