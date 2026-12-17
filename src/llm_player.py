"""Can a frontier LLM fight? An LLM plays one side inside the dream against recorded human inputs.

Same setting as the replay-opponent test (src/eval_agent.py): real 60-frame history, then the
opponent presses exactly what the real player pressed. Every `--decision-every` frames the LLM reads
the current dreamed state as text and picks one move from a fixed menu (MACROS); the move's
controller input is held until the next decision. A random-move player uses the same menu and
timing. The real player's own inputs, the behavior-cloned policy and the RL agent play the very same
episodes (every frame, their native interface), so all results are paired per episode.

    python -m src.llm_player --world-model runs/<wm>/best.pt --policy runs/policy_full/best.pt \
        --agent runs/<agent>/latest.pt --episodes 256 --variants nothink think \
        --output runs/llm_player/nemotron.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path

import aiohttp
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import discover_split_files
from src.dynamics import next_state
from src.eval_agent import swap_batch
from src.imagine import checkpoint_delay, imagine, load_policy, reward
from src.llm_world import STAGE_GEOMETRY, ask, name_of
from src.imagine import load_world_model
from src.policy import MeleePolicy
from src.stats import bootstrap, paired
from src.train_agent import in_game_dataset

try:
    from slippi.id import ActionState, CSSCharacter, Stage
except ImportError:  # pragma: no cover
    ActionState = CSSCharacter = Stage = None


def pad(stick=(0.0, 0.0), c=(0.0, 0.0), trigger=0.0, buttons="") -> list[float]:
    """Controller vector: main stick x/y, C-stick x/y, analog trigger, buttons A B X Y Z L R."""
    return [stick[0], stick[1], c[0], c[1], trigger] + [1.0 if b in buttons else 0.0 for b in "ABXYZLR"]


MACROS = {
    "wait": pad(),
    "walk_left": pad((-0.5, 0)), "walk_right": pad((0.5, 0)),
    "dash_left": pad((-1, 0)), "dash_right": pad((1, 0)),
    "crouch_or_fastfall": pad((0, -1)),
    "jump": pad(buttons="X"), "jump_left": pad((-1, 0), buttons="X"), "jump_right": pad((1, 0), buttons="X"),
    "jab_or_neutral_air": pad(buttons="A"),
    "tilt_or_air_left": pad((-0.5, 0), buttons="A"), "tilt_or_air_right": pad((0.5, 0), buttons="A"),
    "up_tilt_or_up_air": pad((0, 0.5), buttons="A"), "down_tilt_or_down_air": pad((0, -0.5), buttons="A"),
    "smash_left": pad(c=(-1, 0)), "smash_right": pad(c=(1, 0)),
    "up_smash": pad(c=(0, 1)), "down_smash": pad(c=(0, -1)),
    "neutral_special": pad(buttons="B"),
    "side_special_left": pad((-1, 0), buttons="B"), "side_special_right": pad((1, 0), buttons="B"),
    "up_special": pad((0, 1), buttons="B"),
    "up_special_left": pad((-0.7, 0.7), buttons="B"), "up_special_right": pad((0.7, 0.7), buttons="B"),
    "down_special": pad((0, -1), buttons="B"),
    "shield": pad(trigger=1.0, buttons="R"),
    "roll_left": pad((-1, 0), (0, 0), 1.0, "R"), "roll_right": pad((1, 0), (0, 0), 1.0, "R"),
    "spot_dodge": pad((0, -1), (0, 0), 1.0, "R"),
    "grab": pad(buttons="Z"),
}

SYSTEM = """You are playing Super Smash Bros. Melee (60 frames per second) as player P1 against a human opponent P2.
Goal: deal damage and knock the opponent off the stage (take their stock) while not losing your own stock.
Positions are game units; y=0 is the main platform surface, positive y is up; falling far below the stage or
past the side/top blast zones loses a stock. Every 10 frames you choose ONE move from this menu; its input is held
for the next 10 frames:
""" + ", ".join(MACROS) + """.
"_or_air" moves are ground attacks on the ground and aerial attacks in the air. Specials with a direction
also help recover back to the stage. Answer with JSON {"move": "<one menu item>"} and nothing after it."""


def describe(raw: torch.Tensor, action: torch.Tensor, characters, stage: int, frame: int, horizon: int,
             history: list[str]) -> str:
    """Text for one episode at a decision point: raw [2, 12], action [2]."""
    lines = [f"Stage: {name_of(Stage, stage)} ({STAGE_GEOMETRY.get(stage, 'geometry unknown')}).",
             f"You (P1) are {characters[0]}; the opponent (P2) is {characters[1]}. Frame {frame} of {horizon}."]
    for player, label in ((0, "P1 (you)"), (1, "P2 (opponent)")):
        s = raw[player].tolist()
        lines.append(f"{label}: x={s[0]:.1f} y={s[1]:.1f} vx={s[2]:.2f} vy={s[3]:.2f} damage={s[4]:.0f}% "
                     f"shield={s[5]:.0f} facing={'right' if s[6] >= 0 else 'left'} jumps_left={s[7]:.0f} "
                     f"hitstun={s[8]:.0f} action={name_of(ActionState, action[player])} "
                     f"{'airborne' if s[11] > 0.5 else 'grounded'} stocks={s[10]:.0f}")
    if history:
        lines.append("Your recent moves: " + ", ".join(history[-6:]))
    lines.append("Choose your next move.")
    return "\n".join(lines)


def parse_move(text: str) -> str | None:
    match = re.findall(r'"move"\s*:\s*"([a-z_]+)"', text or "")
    if match and match[-1] in MACROS:
        return match[-1]
    words = [w for w in re.findall(r"[a-z_]+", (text or "").lower()) if w in MACROS]
    return words[-1] if words else None


async def play(world, batch: dict, context: int, horizon: int, every: int, device, chooser) -> dict:
    """One batch of dreamed episodes with player 0 driven by `chooser` (async: list of moves per
    episode) and player 1 replaying its recorded inputs. Same stepping and reward as imagine()."""
    state = (batch["state"].to(device) - world.mean) / world.std
    controller = batch["input"].to(device)
    action = batch["action"].to(device).long()
    character, stage = batch["character"].to(device), batch["stage"].to(device)
    offset = 1 if world.input_next else 0
    world_hidden = world.model(state[:, :context - 1], controller[:, offset:context - 1 + offset],
                               action=action[:, :context - 1], character=character, stage=stage)["hidden"]
    last = slice(context - 1, context)
    current, current_action, previous_inputs = state[:, last], action[:, last], controller[:, last]
    size = state.shape[0]
    alive = torch.ones(size, device=device)
    totals = {key: torch.zeros(size, device=device) for key in
              ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost", "frames")}
    held = torch.zeros(size, 1, 12, device=device)
    moves: list[list[str]] = [[] for _ in range(size)]
    fallbacks = 0
    for step in range(horizon):
        if step % every == 0:
            raw = current[:, 0] * world.std + world.mean
            choices = await chooser(raw, current_action[:, 0], step, alive, moves)
            for index, move in enumerate(choices):
                if move is None:
                    fallbacks += int(alive[index] > 0)
                    move = "wait"
                moves[index].append(move)
                held[index, 0] = torch.tensor(MACROS[move], device=device)
        inputs = torch.stack([held, controller[:, context + step:context + step + 1, 1]], dim=2)
        world_input = inputs if world.input_next else previous_inputs
        output = world.model(current, world_input, world_hidden, action=current_action, character=character, stage=stage)
        world_hidden = output["hidden"]
        following = next_state(current, output["state_delta"], world.mean, world.std, world.delta_scale,
                               world.kinematic).clamp(-20, 20)
        following_action = output["action_logits"].argmax(-1)
        value, damage, lost = reward(current[:, 0] * world.std + world.mean, following[:, 0] * world.std + world.mean,
                                     current_action[:, 0], following_action[:, 0], 0.01, 1.0)
        totals["return"] += value * alive
        totals["damage_dealt"] += damage[:, 1] * alive
        totals["damage_taken"] += damage[:, 0] * alive
        totals["stocks_taken"] += lost[:, 1] * alive
        totals["stocks_lost"] += lost[:, 0] * alive
        totals["frames"] += alive
        alive = alive * (lost.sum(-1) == 0).float()
        current, current_action, previous_inputs = following, following_action, inputs
    result = {key: value.cpu().numpy() for key, value in totals.items()}
    result["fallbacks"] = fallbacks
    result["moves"] = moves
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--agent", type=Path, action="append", default=[], help="RL agent checkpoint(s)")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--episodes", type=int, default=256, help="Per variant; both points of view of episodes/2 windows")
    parser.add_argument("--think-episodes", type=int, default=64, help="The thinking variant is slow: first N episodes")
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=180)
    parser.add_argument("--decision-every", type=int, default=10)
    parser.add_argument("--variants", nargs="+", default=["nothink", "think"])
    parser.add_argument("--endpoint", default="http://localhost:6000/v1")
    parser.add_argument("--model", default="nvidia/nemotron-3.5-super-vl-120b-a12b")
    parser.add_argument("--think-tokens", type=int, default=16000)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--replay", type=Path, help="Responses jsonl of an earlier run: replay its logged moves "
                        "instead of asking the LLM (the dream is deterministic, so this reproduces the games)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)  # evaluation only (also covers the async episode loop)
    torch.manual_seed(1234)
    random.seed(1234)
    world = load_world_model(args.world_model, device)
    bc = load_policy(args.policy, device).eval()
    agents = {}
    for path in args.agent:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = MeleePolicy(**checkpoint["model_config"]).to(device).eval()
        agent.load_state_dict(checkpoint["agent"])
        agent.delay = checkpoint_delay(checkpoint)
        agents[f"rl:{path.parent.name}"] = agent

    files = discover_split_files(args.processed, "test")[:400]
    loader = DataLoader(in_game_dataset(files, args.context, args.horizon), batch_size=args.episodes // 2,
                        shuffle=True, generator=torch.Generator().manual_seed(5), drop_last=True)
    window = next(iter(loader))
    batch = {key: torch.cat([window[key], swap_batch(window)[key]]) for key in window}  # both points of view
    characters = [[name_of(CSSCharacter, c) for c in row] for row in batch["character"].tolist()]
    stages = batch["stage"].reshape(-1).tolist()

    results = {}
    # Native-interface players on the same episodes.
    recorded = batch["input"].to(device)
    window_inputs = {"agent_inputs": recorded[:, args.context:args.context + args.horizon, 0],
                     "opponent_inputs": recorded[:, args.context:args.context + args.horizon, 1]}
    with torch.no_grad():
        for name, policy, inputs in (("human", bc, window_inputs),
                                     ("bc", bc, {"opponent_inputs": window_inputs["opponent_inputs"]}),
                                     *((n, a, {"opponent_inputs": window_inputs["opponent_inputs"]}) for n, a in agents.items())):
            rollout = imagine(world, policy, bc, batch, args.context, args.horizon, device, 1.0, 1.0, 0.01, 1.0, **inputs)
            results[name] = {"return": rollout["reward"].sum(1).cpu().numpy(),
                             **{k: rollout[k].sum(1).cpu().numpy() for k in
                                ("damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")}}

    async def random_chooser(raw, action, step, alive, moves):
        return [random.choice(list(MACROS)) for _ in range(raw.shape[0])]

    results["random_moves"] = asyncio.run(play(world, batch, args.context, args.horizon, args.decision_every, device,
                                               random_chooser))
    replayed = {}
    if args.replay:
        for line in args.replay.open():
            record = json.loads(line)
            replayed[(record["variant"], record["episode"], record["step"])] = record["move"]
    log_path = args.output.with_suffix(".responses.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w")
    timing = {}
    for variant in args.variants:
        thinking = variant == "think"
        count = args.think_episodes if thinking else args.episodes
        sub = {key: value[:count] for key, value in batch.items()}
        semaphore = asyncio.Semaphore(args.concurrency)

        async def replay_chooser(raw, action, step, alive, moves, variant=variant):
            return [replayed.get((variant, index, step)) if alive[index] > 0 else "wait" for index in range(raw.shape[0])]

        async def llm_chooser(raw, action, step, alive, moves, thinking=thinking):
            async with aiohttp.ClientSession() as session:
                async def one(index):
                    if alive[index] == 0:
                        return "wait"
                    prompt = describe(raw[index], action[index].tolist(), characters[index], stages[index],
                                      step, args.horizon, moves[index])
                    reply = await ask(session, args.endpoint, args.model,
                                      [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                      args.think_tokens if thinking else 300, 0.6, semaphore, thinking)
                    move = parse_move(reply["content"])
                    log.write(json.dumps({"variant": variant, "episode": index, "step": step, "move": move,
                                          "content": reply["content"][-500:], "seconds": reply["seconds"],
                                          "usage": reply.get("usage"), "error": reply.get("error")}) + "\n")
                    return move
                return await asyncio.gather(*(one(i) for i in range(raw.shape[0])))

        started = time.time()
        results[f"llm_{variant}"] = asyncio.run(play(world, sub, args.context, args.horizon, args.decision_every, device,
                                                     replay_chooser if args.replay else llm_chooser))
        timing[variant] = time.time() - started
        print(f"llm_{variant}: {count} episodes in {timing[variant]:.0f}s, "
              f"fallbacks {results[f'llm_{variant}']['fallbacks']}", flush=True)
    log.close()

    keys = ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")
    summary = {"episodes": args.episodes, "think_episodes": args.think_episodes, "horizon": args.horizon,
               "decision_every": args.decision_every, "model": args.model, "timing_seconds": timing, "methods": {},
               "paired_return_minus_bc": {}, "per_episode": {}}
    for name, result in results.items():
        count = len(result["return"])
        summary["methods"][name] = {key: bootstrap(result[key]) for key in keys}
        summary["methods"][name]["episodes"] = count
        if "fallbacks" in result:
            summary["methods"][name]["fallbacks"] = result["fallbacks"]
            moves = [m for episode in result["moves"] for m in episode]
            summary["methods"][name]["move_counts"] = {m: moves.count(m) for m in sorted(set(moves))}
        summary["paired_return_minus_bc"][name] = paired(result["return"], results["bc"]["return"][:count])
        summary["per_episode"][name] = {key: np.round(result[key], 5).tolist() for key in keys}
    args.output.write_text(json.dumps(summary, indent=2))
    for name, method in summary["methods"].items():
        print(f"{name:32s} n={method['episodes']:4d} return {method['return']['mean']:+.4f} "
              f"[{method['return']['low']:+.4f}, {method['return']['high']:+.4f}] "
              f"taken {method['stocks_taken']['mean']:.3f} lost {method['stocks_lost']['mean']:.3f} "
              f"dealt {method['damage_dealt']['mean']:.2f}")


if __name__ == "__main__":
    main()
