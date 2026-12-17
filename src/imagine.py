"""Dreaming: let an agent fight inside the world model.

One imagined episode:
1. Take a real 120-frame window from a replay. The first `context` frames are real history: the
   world model and both policies read them to build up their memory (burn-in).
2. From there, every frame:
   - the agent (player 0) and the opponent (player 1) each choose their next controller input
     from what they see; neither sees the other's controller,
   - the world model predicts the next frame from both inputs,
   - the agent gets a reward from the change: damage dealt minus damage taken, plus or minus a
     larger amount per stock.
3. The episode ends after `horizon` frames, or at the first stock lost by either player: the
   world model was not trained on respawns (see --max-speed), so nothing after one is trusted.

The world model and opponent are frozen. The opponent is the behavior-cloned policy, so from the
agent's point of view it is part of the environment. A frozen copy of the same policy (the
"reference") also watches the agent's view; the RL loss keeps the agent close to it (KL penalty)
so it stays human-like and has less room to exploit world-model errors.

Timing matches live play: after frame t, each player picks its input for frame t+1. A world model
trained with --input-next consumes that input to predict frame t+1; an older one consumes the
input of frame t (a one-frame lag).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from src.dynamics import next_state
from src.model import MeleeWorldModel
from src.policy import MeleePolicy, kl_divergence, log_prob, sample_controller

PERCENT = 4
STOCKS = 10
LAST_DEATH_ACTION = 10  # action states 0-10 are DEAD_DOWN ... DEAD_UP_FALL_HIT_CAMERA_ICE (KO'd)


def knocked_out(previous_action: torch.Tensor, next_action: torch.Tensor) -> torch.Tensor:
    """[B, 2] 1.0 where a player enters a death state this frame. In real replays every stock loss
    happens on exactly that frame; the world model predicts action states far better than the
    stock count, so this is the KO signal."""
    return ((previous_action > LAST_DEATH_ACTION) & (next_action <= LAST_DEATH_ACTION)).float()


@dataclass
class WorldModel:
    model: MeleeWorldModel
    mean: torch.Tensor
    std: torch.Tensor
    delta_scale: torch.Tensor
    kinematic: bool
    input_next: bool


def load_world_model(path: str | Path, device: torch.device) -> WorldModel:
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    stats = json.loads((path.parent / "stats.json").read_text())
    target_config = checkpoint.get("target_config", {})
    model = MeleeWorldModel(**checkpoint["model_config"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    model.requires_grad_(False)
    mean = torch.tensor(stats["mean"], device=device)
    std = torch.tensor(stats["std"], device=device)
    scale = torch.tensor(stats["delta_std"], device=device) if target_config.get("delta_norm") else torch.ones_like(std)
    return WorldModel(model, mean, std, scale, target_config.get("kinematic", False),
                      target_config.get("input_next", False))


def load_policy(path: str | Path, device: torch.device) -> MeleePolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    policy = MeleePolicy(**checkpoint["model_config"]).to(device)
    policy.load_state_dict(checkpoint["model"])
    policy.delay = checkpoint_delay(checkpoint)
    return policy


def checkpoint_delay(checkpoint: dict) -> int:
    """Reaction delay of a behavior-cloning (target_config) or RL (delay) checkpoint; 1 if undelayed."""
    return int(checkpoint.get("delay") or (checkpoint.get("target_config") or {}).get("delay", 1))


def reward(previous_raw: torch.Tensor, next_raw: torch.Tensor, previous_action: torch.Tensor,
           next_action: torch.Tensor, damage_scale: float = 0.01,
           stock_value: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Agent (player 0) reward for one frame. States [B, 2, 12] raw, actions [B, 2].

    Returns (reward [B], damage [B, 2] percent each player took, stock_lost [B, 2]).
    A stock counts as lost when the player enters a death state or the stock count drops.
    Percent drops to 0 when a stock is lost, so only increases count as damage.
    """
    damage = (next_raw[..., PERCENT] - previous_raw[..., PERCENT]).clamp(0, 60)
    count_drop = (previous_raw[..., STOCKS].round() - next_raw[..., STOCKS].round()).clamp(0, 1)
    stock_lost = torch.maximum(count_drop, knocked_out(previous_action, next_action))
    value = damage_scale * (damage[:, 1] - damage[:, 0]) + stock_value * (stock_lost[:, 1] - stock_lost[:, 0])
    return value, damage, stock_lost


def swap(tensor: torch.Tensor, player_dim: int) -> torch.Tensor:
    return tensor.flip(player_dim)


def imagine(world: WorldModel, agent: MeleePolicy, opponent: MeleePolicy, batch: dict, context: int,
            horizon: int, device: torch.device, temperature: float = 1.0, opponent_temperature: float = 1.0,
            damage_scale: float = 0.01, stock_value: float = 1.0, agent_inputs: torch.Tensor | None = None,
            opponent_inputs: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Roll out `horizon` imagined frames. Gradients flow only through the agent's outputs.

    agent_inputs / opponent_inputs [B, H, 12], when given, replace that side's choices with
    recorded inputs (e.g. the real player's, from the replay) instead of sampling its policy.

    Returns per-step tensors [B, H]: log_prob, reward, alive (1 until the episode ends), kl (agent
    vs reference), damage_dealt, damage_taken, stocks_taken, stocks_lost; and features [B, H+1, F]
    (the agent's memory at each decision, plus one after the last frame for bootstrapping).

    Reaction delay (policy.delay = d, see src/policy.as_player): a decision made at step s is applied
    at step s+d-1. The first d-1 dreamed frames replay the inputs the real player had already committed,
    and during the burn-in each policy sees its own input d-1 frames ahead, exactly as in training.
    Recorded inputs (agent_inputs / opponent_inputs) are applied as given.
    """
    state_raw = batch["state"].to(device)
    controller = batch["input"].to(device)
    action = batch["action"].to(device).long()
    character = batch["character"].to(device)
    stage = batch["stage"].to(device)
    state = (state_raw - world.mean) / world.std

    def views(frames_state, frames_action, own_input, opponent_input):
        agent_view = (frames_state, frames_action, own_input, character, stage)
        opponent_view = (swap(frames_state, 2), swap(frames_action, 2), opponent_input, swap(character, 1), stage)
        return agent_view, opponent_view

    agent_delay = 1 if agent_inputs is not None else getattr(agent, "delay", 1)
    opponent_delay = 1 if opponent_inputs is not None else getattr(opponent, "delay", 1)
    # The burn-in shows each policy its input `trained_delay`-1 frames ahead, as in its training. A policy
    # trained undelayed but run with a delay (policy.trained_delay=1, policy.delay=d) is simply slowed down.
    agent_view_delay = 1 if agent_inputs is not None else getattr(agent, "trained_delay", agent_delay)
    opponent_view_delay = 1 if opponent_inputs is not None else getattr(opponent, "trained_delay", opponent_delay)
    agent_decisions, opponent_decisions = [], []

    def own(player: int, delay: int, start: int, stop: int):
        return controller[:, start + delay - 1:stop + delay - 1, player]

    # Burn-in on real history. Memory up to frame context-2 needs no gradient.
    with torch.no_grad():
        agent_view, opponent_view = views(state[:, :context - 1], action[:, :context - 1],
                                          own(0, agent_view_delay, 0, context - 1),
                                          own(1, opponent_view_delay, 0, context - 1))
        agent_hidden = agent(*agent_view)["hidden"]
        reference_hidden = opponent(*agent_view)["hidden"]
        opponent_hidden = opponent(*opponent_view)["hidden"]
        offset = 1 if world.input_next else 0
        world_hidden = world.model(state[:, :context - 1], controller[:, offset:context - 1 + offset],
                                   action=action[:, :context - 1], character=character, stage=stage)["hidden"]

    last = slice(context - 1, context)
    agent_view, opponent_view = views(state[:, last], action[:, last], own(0, agent_view_delay, context - 1, context),
                                      own(1, opponent_view_delay, context - 1, context))
    agent_out = agent(*agent_view, hidden=agent_hidden)
    with torch.no_grad():
        reference_out = opponent(*agent_view, hidden=reference_hidden)
        opponent_out = opponent(*opponent_view, hidden=opponent_hidden)

    current, current_action = state[:, last], action[:, last]
    previous_inputs = controller[:, last]
    alive = torch.ones(state.shape[0], device=device)
    records = {key: [] for key in ("log_prob", "reward", "alive", "kl", "damage_dealt", "damage_taken",
                                   "stocks_taken", "stocks_lost")}
    features = [agent_out["features"][:, -1]]

    for step in range(horizon):
        with torch.no_grad():
            agent_input = (agent_inputs[:, step:step + 1] if agent_inputs is not None
                           else sample_controller(agent_out, temperature))
            opponent_input = (opponent_inputs[:, step:step + 1] if opponent_inputs is not None
                              else sample_controller(opponent_out, opponent_temperature))
        records["log_prob"].append(log_prob(agent_out, agent_input)[:, -1])
        records["kl"].append(kl_divergence(agent_out, reference_out)[:, -1])
        agent_decisions.append(agent_input)
        opponent_decisions.append(opponent_input)
        applied = []
        for player, delay, decisions in ((0, agent_delay, agent_decisions), (1, opponent_delay, opponent_decisions)):
            if step < delay - 1:  # committed before the dream started
                applied.append(controller[:, context + step:context + step + 1, player])
            else:
                applied.append(decisions[step - (delay - 1)])
        inputs = torch.stack(applied, dim=2)  # [B, 1, 2, 12]

        with torch.no_grad():
            world_input = inputs if world.input_next else previous_inputs
            output = world.model(current, world_input, world_hidden, action=current_action,
                                 character=character, stage=stage)
            world_hidden = output["hidden"]
            following = next_state(current, output["state_delta"], world.mean, world.std, world.delta_scale,
                                   world.kinematic).clamp(-20, 20)
            following_action = output["action_logits"].argmax(-1)
            value, damage, stock_lost = reward(current[:, 0] * world.std + world.mean,
                                               following[:, 0] * world.std + world.mean, current_action[:, 0],
                                               following_action[:, 0], damage_scale, stock_value)

        records["alive"].append(alive)
        records["reward"].append(value * alive)
        records["damage_dealt"].append(damage[:, 1] * alive)
        records["damage_taken"].append(damage[:, 0] * alive)
        records["stocks_taken"].append(stock_lost[:, 1] * alive)
        records["stocks_lost"].append(stock_lost[:, 0] * alive)
        alive = alive * (stock_lost.sum(-1) == 0).float()

        current, current_action, previous_inputs = following, following_action, inputs
        agent_view, opponent_view = views(current, current_action, agent_input, opponent_input)
        agent_out = agent(*agent_view, hidden=agent_out["hidden"])
        features.append(agent_out["features"][:, -1])
        with torch.no_grad():
            reference_out = opponent(*agent_view, hidden=reference_out["hidden"])
            opponent_out = opponent(*opponent_view, hidden=opponent_out["hidden"])

    result = {key: torch.stack(values, dim=1) for key, values in records.items()}
    result["features"] = torch.stack(features, dim=1)
    return result
