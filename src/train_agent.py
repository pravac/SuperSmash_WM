"""Train an agent by reinforcement learning inside the world model (actor-critic on imagined fights).

    python -m src.train_agent --world-model runs/<world model>/best.pt --policy runs/policy_20k/best.pt \
        --processed data/processed/replays_20k --runs runs/agent_v1

Each iteration dreams a batch of episodes (src/imagine.py) starting from real replay moments, then
updates the agent:
- critic: a small value head on the agent's memory predicts the discounted future reward,
- actor: raise the log-probability of inputs whose outcome beat the critic's expectation
  (advantage, estimated with GAE), lower it for the rest,
- KL penalty: stay close to the behavior-cloned policy the agent started from.

Every --eval-every iterations, the agent and the unchanged behavior-cloned policy are both scored
on the same fixed validation starts and random seed, so the difference is what RL added (inside
the dream; real-game transfer is a separate check).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import SequenceDataset, discover_split_files
from src.eval import GAME_START_FRAME
from src.imagine import imagine, load_policy, load_world_model


def in_game_dataset(files, context: int, horizon: int = 60) -> SequenceDataset:
    """Windows whose burn-in starts after the pre-game countdown, long enough to hold the burn-in plus a
    `horizon`-frame episode of recorded inputs (at least the usual 120 frames, so 60-frame results are unchanged)."""
    length = max(120, context + horizon)
    dataset = SequenceDataset(files, sequence_length=length, window_stride=length)
    dataset.windows = [(path, start) for path, start in dataset.windows if start >= GAME_START_FRAME]
    return dataset


def advantages(rewards, values, alive, ended, gamma: float, lam: float):
    """GAE over [B, H] rewards; values [B, H+1]. alive[t] is 1 while the episode is running at step t;
    ended[t] is 1 where step t lost a stock (terminal: no bootstrap past it). An episode still running
    after the last step is cut off, not over, so it bootstraps from the final value."""
    horizon = rewards.shape[1]
    running = torch.zeros_like(rewards[:, 0])
    result = torch.zeros_like(rewards)
    for t in reversed(range(horizon)):
        continues = alive[:, t] * (1 - ended[:, t])
        delta = rewards[:, t] + gamma * values[:, t + 1] * continues - values[:, t]
        running = delta + gamma * lam * continues * running
        result[:, t] = running * alive[:, t]
    return result


def episode_stats(rollout) -> dict:
    alive = rollout["alive"]
    return {
        "return": float(rollout["reward"].sum(1).mean()),
        "damage_dealt": float(rollout["damage_dealt"].sum(1).mean()),
        "damage_taken": float(rollout["damage_taken"].sum(1).mean()),
        "stocks_taken": float(rollout["stocks_taken"].sum(1).mean()),
        "stocks_lost": float(rollout["stocks_lost"].sum(1).mean()),
        "kl": float((rollout["kl"].detach() * alive).sum() / alive.sum().clamp(min=1)),
        "frames": float(alive.sum(1).mean()),
    }


@torch.no_grad()
def evaluate(world, agent, reference, batches, args, device) -> dict:
    """Mean episode stats of `agent` over fixed batches with a fixed seed."""
    generator_state = torch.random.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(1234)
    totals: dict[str, float] = {}
    for batch in batches:
        stats = episode_stats(imagine(world, agent, reference, batch, args.context, args.horizon, device,
                                      args.temperature, args.opponent_temperature, args.damage_scale, args.stock_value))
        for key, value in stats.items():
            totals[key] = totals.get(key, 0.0) + value / len(batches)
    torch.random.set_rng_state(generator_state[0])
    if generator_state[1] is not None:
        torch.cuda.set_rng_state_all(generator_state[1])
    return totals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True, help="Behavior-cloned policy: agent start, opponent, KL reference")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--runs", type=Path, default=Path("runs/agent"))
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--value-learning-rate", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--damage-scale", type=float, default=0.01, help="Reward per percent of damage")
    parser.add_argument("--stock-value", type=float, default=1.0, help="Reward per stock taken (penalty per stock lost)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--opponent-temperature", type=float, default=1.0)
    parser.add_argument("--max-replays", type=int, help="Limit replays loaded (for quick runs)")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.runs.mkdir(parents=True, exist_ok=True)
    (args.runs / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    world = load_world_model(args.world_model, device)
    reference = load_policy(args.policy, device).eval().requires_grad_(False)
    agent = copy.deepcopy(reference).train().requires_grad_(True)
    value_head = nn.Sequential(nn.Linear(agent.stick_head.in_features, 256), nn.Tanh(), nn.Linear(256, 1)).to(device)
    optimizer = torch.optim.Adam([
        {"params": agent.parameters(), "lr": args.learning_rate},
        {"params": value_head.parameters(), "lr": args.value_learning_rate},
    ])

    train_files = discover_split_files(args.processed, "train")[:args.max_replays]
    val_files = discover_split_files(args.processed, "val")[:args.max_replays and max(1, args.max_replays // 8)]
    train_loader = DataLoader(in_game_dataset(train_files, args.context, args.horizon), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_generator = torch.Generator().manual_seed(99)
    val_loader = DataLoader(in_game_dataset(val_files, args.context, args.horizon), batch_size=args.batch_size, shuffle=True,
                            generator=val_generator, drop_last=True)
    eval_batches = [batch for _, batch in zip(range(args.eval_batches), val_loader)]

    start = 0
    latest = args.runs / "latest.pt"
    if latest.exists():
        checkpoint = torch.load(latest, map_location=device, weights_only=True)
        agent.load_state_dict(checkpoint["agent"])
        value_head.load_state_dict(checkpoint["value_head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["iteration"] + 1
        print(f"Resumed at iteration {start}", flush=True)
    else:
        baseline = evaluate(world, reference, reference, eval_batches, args, device)
        (args.runs / "baseline.json").write_text(json.dumps(baseline, indent=2))
        print(json.dumps({"baseline_bc_policy": baseline}), flush=True)

    iterator = iter(train_loader)
    for iteration in range(start, args.iterations):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        rollout = imagine(world, agent, reference, batch, args.context, args.horizon, device,
                          args.temperature, args.opponent_temperature, args.damage_scale, args.stock_value)
        alive = rollout["alive"]
        values = value_head(rollout["features"].detach()).squeeze(-1)  # [B, H+1]
        ended = (rollout["stocks_taken"] + rollout["stocks_lost"]).clamp(max=1)
        advantage = advantages(rollout["reward"], values.detach(), alive, ended, args.gamma, args.lam)
        returns = advantage + values[:, :-1].detach()
        frames = alive.sum().clamp(min=1)
        normalized = (advantage - (advantage * alive).sum() / frames) / (advantage[alive > 0].std() + 1e-6)
        policy_loss = -(rollout["log_prob"] * normalized.detach() * alive).sum() / frames
        value_loss = ((values[:, :-1] - returns).pow(2) * alive).sum() / frames
        kl_loss = (rollout["kl"] * alive).sum() / frames
        loss = policy_loss + value_loss + args.kl_weight * kl_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(agent.parameters()) + list(value_head.parameters()), 1.0)
        optimizer.step()

        if iteration % 10 == 0:
            stats = episode_stats(rollout)
            stats.update({"iteration": iteration, "policy_loss": float(policy_loss), "value_loss": float(value_loss)})
            print(json.dumps(stats), flush=True)
        if (iteration + 1) % args.eval_every == 0 or iteration + 1 == args.iterations:
            agent.eval()
            result = {"iteration": iteration, **evaluate(world, agent, reference, eval_batches, args, device)}
            agent.train()
            print(json.dumps({"eval": result}), flush=True)
            with (args.runs / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(result) + "\n")
            torch.save({"iteration": iteration, "agent": agent.state_dict(), "value_head": value_head.state_dict(),
                        "optimizer": optimizer.state_dict(), "model_config": json.loads(json.dumps(
                            torch.load(args.policy, map_location="cpu", weights_only=True)["model_config"]))}, latest)


if __name__ == "__main__":
    main()
