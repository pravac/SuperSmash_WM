"""Replay-opponent test: fight a real player's recorded inputs inside the dream.

For each real 120-frame window (test split, after the countdown), the first 60 frames are real
history. For the next 60 frames the opponent presses exactly what the real player pressed (a
recording: it does not react). Three agents take over the other side:
- human:  the real player's own recorded inputs (what actually happened, replayed in the dream),
- bc:     the behavior-cloned policy,
- rl:     the RL agent (optional, --agent).

Each window is used from both players' points of view. Scores are the dream reward (damage dealt
minus taken, +/- per stock) over 60 frames, ending at the first stock lost.

It also scores the human's *real* outcome from the replay itself and reports how well the dream
reproduces it (correlation per episode), i.e. how far the dream's reward can be trusted.

    python -m src.eval_agent --world-model runs/<wm>/best.pt --policy runs/policy_20k/best.pt \
        --agent runs/agent_v1/latest.pt --output runs/agent_v1/replay_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import discover_split_files
from src.imagine import checkpoint_delay, imagine, load_policy, load_world_model, reward
from src.policy import MeleePolicy
from src.train_agent import in_game_dataset


def swap_batch(batch: dict) -> dict:
    swapped = dict(batch)
    for key in ("state", "input", "action", "next_state", "next_action", "next_input"):
        if key in swapped:
            swapped[key] = batch[key].flip(2)
    swapped["character"] = batch["character"].flip(1)
    return swapped


def real_outcome(batch: dict, context: int, horizon: int, device, damage_scale: float, stock_value: float) -> dict:
    """Reward the agent (player 0) actually got in the replay over the same frames, same rules."""
    state = batch["state"].to(device)
    action = batch["action"].to(device).long()
    alive = torch.ones(state.shape[0], device=device)
    totals = {"return": 0.0, "damage_dealt": 0.0, "damage_taken": 0.0}
    per_episode = torch.zeros(state.shape[0], device=device)
    dealt = torch.zeros_like(per_episode)
    taken = torch.zeros_like(per_episode)
    for t in range(context - 1, context - 1 + horizon):
        value, damage, stock_lost = reward(state[:, t], state[:, t + 1], action[:, t], action[:, t + 1],
                                           damage_scale, stock_value)
        per_episode += value * alive
        dealt += damage[:, 1] * alive
        taken += stock_lost[:, 1] * alive
        totals["damage_taken"] += float((damage[:, 0] * alive).sum())
        alive = alive * (stock_lost.sum(-1) == 0).float()
    totals["return"] = float(per_episode.sum())
    totals["stocks_taken"] = float(taken.sum())
    totals["damage_dealt"] = float(dealt.sum())
    return {"totals": totals, "return": per_episode, "damage_dealt": dealt}


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--agent", type=Path, help="RL agent checkpoint (src.train_agent latest.pt)")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-replays", type=int, default=400)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--damage-scale", type=float, default=0.01)
    parser.add_argument("--stock-value", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slow-down", type=int, default=0,
                        help="Apply every policy's decisions this many frames later than it was trained for")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)
    world = load_world_model(args.world_model, device)
    bc = load_policy(args.policy, device).eval()
    agents = {"bc": bc}
    if args.agent:
        checkpoint = torch.load(args.agent, map_location=device, weights_only=True)
        rl = MeleePolicy(**checkpoint["model_config"]).to(device).eval()
        rl.load_state_dict(checkpoint["agent"])
        rl.delay = checkpoint_delay(checkpoint)
        agents["rl"] = rl
    for policy in agents.values():
        policy.trained_delay = policy.delay
        policy.delay += args.slow_down

    files = discover_split_files(args.processed, args.split)[:args.max_replays]
    loader = DataLoader(in_game_dataset(files, args.context, args.horizon), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(5), drop_last=True)
    keys = ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost", "frames")
    sums = {name: {key: 0.0 for key in keys} for name in ("human", *agents)}
    real_sums = {"return": 0.0, "damage_dealt": 0.0, "damage_taken": 0.0, "stocks_taken": 0.0}
    human_dream, human_real = {"return": [], "damage_dealt": []}, {"return": [], "damage_dealt": []}
    per_episode_all = {name: {key: [] for key in keys} for name in sums}  # for bootstrap error bars
    episodes = 0
    rollout_args = (args.context, args.horizon, device, 1.0, 1.0, args.damage_scale, args.stock_value)
    for _, raw_batch in zip(range(args.batches), loader):
        for batch in (raw_batch, swap_batch(raw_batch)):
            controller = batch["input"].to(device)
            recorded = {
                "agent_inputs": controller[:, args.context:args.context + args.horizon, 0],
                "opponent_inputs": controller[:, args.context:args.context + args.horizon, 1],
            }
            episodes += controller.shape[0]
            for name in sums:
                policy = bc if name == "human" else agents[name]
                inputs = recorded if name == "human" else {"opponent_inputs": recorded["opponent_inputs"]}
                rollout = imagine(world, policy, bc, batch, *rollout_args, **inputs)
                per_episode = {key: rollout[key].sum(1) for key in keys if key in rollout}
                per_episode["return"] = rollout["reward"].sum(1)
                per_episode["frames"] = rollout["alive"].sum(1)
                for key in keys:
                    sums[name][key] += float(per_episode[key].sum())
                    per_episode_all[name][key].append(per_episode[key].cpu())
                if name == "human":
                    human_dream["return"].append(per_episode["return"])
                    human_dream["damage_dealt"].append(per_episode["damage_dealt"])
            real = real_outcome(batch, args.context, args.horizon, device, args.damage_scale, args.stock_value)
            for key in real_sums:
                real_sums[key] += real["totals"][key]
            human_real["return"].append(real["return"])
            human_real["damage_dealt"].append(real["damage_dealt"])

    summary = {name: {key: value / episodes for key, value in values.items()} for name, values in sums.items()}
    summary["human_real"] = {key: value / episodes for key, value in real_sums.items()}
    summary["dream_vs_real_correlation"] = {
        key: correlation(torch.cat(human_dream[key]), torch.cat(human_real[key])) for key in human_dream}
    summary["episodes"] = episodes
    summary["per_episode"] = {name: {key: [round(v, 5) for v in torch.cat(values).tolist()] for key, values in table.items()}
                              for name, table in per_episode_all.items()}
    summary["per_episode"]["human_real"] = {"return": [round(v, 5) for v in torch.cat(human_real["return"]).tolist()]}
    summary["config"] = {k: str(v) for k, v in vars(args).items()}
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text)
    print(json.dumps({key: value for key, value in summary.items() if key != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
