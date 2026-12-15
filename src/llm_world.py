"""Can a frontier LLM predict Melee frames? Score an LLM as a world model against the GRU.

For each test rollout, the LLM sees the last `--history` frames of both players' state (as text),
the stage and characters, and the controller inputs both players press over the next 60 frames.
It returns its predicted position, damage and action state for each player 1, 10 and 60 frames
ahead. The trained world models and the copy-last / constant-velocity baselines predict the same
rollouts (open loop, recorded inputs), so every number is paired.

    python -m src.llm_world --world-model runs/<wm>/best.pt [--world-model ...] \
        --rollouts 200 --shots 0 3 --output runs/llm_world/nemotron.json

The LLM is any OpenAI-compatible chat endpoint (default: the local Nemotron server).
Raw responses are kept next to the output (<output>.responses.jsonl) for auditing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import aiohttp
import numpy as np
import torch

from src.baselines import constant_velocity, copy_last, rollout as baseline_rollout
from src.dataset import discover_split_files
from src.eval import model_rollout, start_frames
from src.imagine import load_world_model
from src.stats import bootstrap, paired

try:
    from slippi.id import ActionState, CSSCharacter, Stage
except ImportError:  # pragma: no cover
    ActionState = CSSCharacter = Stage = None

HORIZONS = (1, 10, 60)
BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R")
# Approximate stage geometry (game units): main platform half-width and side/top platforms.
STAGE_GEOMETRY = {
    2: "main platform from x=-63.4 to 63.4 at y=0; platforms at y=22 (x -49.5..-21 and 21..49.5) and y=42.75 (x -14.3..14.3)",
    3: "main platform from x=-87.8 to 87.8 at y=0; platforms at y=25 (x -55..-25 and 25..55)",
    8: "main platform from x=-56 to 56 at y=0; platforms at y=23.5 (x -59.5..-28 and 28..59.5) and y=42 (x -15.8..15.8)",
    28: "main platform from x=-77.3 to 77.3 at y=0; platforms at y=30.2 (x -61.4..-30.7 and 30.7..61.4) and y=51.4 (x -19..19)",
    31: "main platform from x=-68.4 to 68.4 at y=0; platforms at y=27.2 (x -57.6..-20 and 20..57.6) and y=54.4 (x -18.8..18.8)",
    32: "main platform from x=-85.6 to 85.6 at y=0; no other platforms",
}

SYSTEM = """You are an expert on Super Smash Bros. Melee physics and frame data, acting as a game simulator.
The game runs at 60 frames per second. Positions are in game units (a character is roughly 10-15 units tall);
y=0 is the main platform surface, positive y is up. Velocities are units per frame. Damage is percent.
Action states are Melee's internal action-state names (e.g. WAIT, DASH, JUMP_F, FALL, LANDING, ATTACK_11,
ATTACK_AIR_N, DAMAGE_FLY_HI, GUARD, ESCAPE_F, CATCH, CLIFF_WAIT, DEAD_DOWN).
Controller: main stick and C-stick x/y in [-1, 1] (right/up positive), analog trigger in [0, 1], buttons
A (attack), B (special), X/Y (jump), Z (grab), L/R (shield; digital press). Inputs read on a frame affect that frame.
Given the recent frames and the inputs both players will press, predict the future game state.
Answer with a single JSON object and nothing after it."""


def name_of(enum, value: int) -> str:
    try:
        return enum(int(value)).name
    except Exception:
        return str(int(value))


def describe_state(frame: int, state: np.ndarray, action: np.ndarray) -> str:
    parts = []
    for player in range(2):
        s = state[player]
        parts.append(
            f"P{player + 1} x={s[0]:.1f} y={s[1]:.1f} vx={s[2]:.2f} vy={s[3]:.2f} dmg={s[4]:.0f} shield={s[5]:.0f} "
            f"face={'R' if s[6] >= 0 else 'L'} jumps={s[7]:.0f} hitstun={s[8]:.0f} act={name_of(ActionState, action[player])}"
            f"({s[9]:.0f}) air={int(s[11] > 0.5)} stocks={s[10]:.0f}")
    return f"t={frame:+d} | " + " | ".join(parts)


def describe_input(frame: int, controller: np.ndarray) -> str:
    parts = []
    for player in range(2):
        c = controller[player]
        pressed = "".join(name for name, value in zip(BUTTONS, c[5:12]) if value > 0.5) or "-"
        parts.append(f"P{player + 1} stick=({c[0]:.2f},{c[1]:.2f}) c=({c[2]:.2f},{c[3]:.2f}) trig={c[4]:.2f} btn={pressed}")
    return f"t={frame:+d} | " + " | ".join(parts)


def answer_of(replay: dict, start: int) -> dict:
    return {str(h): {f"P{p + 1}": {"x": round(float(replay["state"][start + h, p, 0]), 1),
                                   "y": round(float(replay["state"][start + h, p, 1]), 1),
                                   "percent": round(float(replay["state"][start + h, p, 4]), 1),
                                   "action": name_of(ActionState, replay["action"][start + h, p])}
                     for p in range(2)} for h in HORIZONS}


def build_problem(replay: dict, start: int, history: int, input_offset: int) -> str:
    characters = [name_of(CSSCharacter, c) for c in replay["character"]]
    stage = int(replay["stage"].reshape(-1)[0])
    lines = [f"Stage: {name_of(Stage, stage)} ({STAGE_GEOMETRY.get(stage, 'geometry unknown')}).",
             f"P1 is {characters[0]}, P2 is {characters[1]}.",
             f"Recent frames (t=0 is now), state with action state (frames into it):"]
    for t in range(-history + 1, 1):
        lines.append(describe_state(t, replay["state"][start + t], replay["action"][start + t]))
    lines.append("Controller inputs pressed on each upcoming frame:")
    for t in range(1, max(HORIZONS) + 1):
        lines.append(describe_input(t, replay["input"][start + t - 1 + input_offset]))
    lines.append('Predict both players at t=+1, t=+10 and t=+60. Answer as JSON: {"1": {"P1": {"x": .., "y": .., '
                 '"percent": .., "action": ".."}, "P2": {...}}, "10": {...}, "60": {...}}')
    return "\n".join(lines)


def parse_answer(text: str) -> dict | None:
    """The last JSON object in the reply that has all three horizons and both players."""
    for match in reversed(list(re.finditer(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", text, re.S))):
        try:
            answer = json.loads(match.group(0))
            out = {}
            for h in HORIZONS:
                row = answer[str(h)]
                out[h] = [{"x": float(row[p]["x"]), "y": float(row[p]["y"]), "percent": float(row[p]["percent"]),
                           "action": re.sub(r"\s*\(.*$", "", str(row[p].get("action", ""))).strip().upper()}
                          for p in ("P1", "P2")]
            return out
        except (ValueError, KeyError, TypeError):
            continue
    return None


async def ask(session, endpoint: str, model: str, messages: list[dict], max_tokens: int, temperature: float,
              semaphore: asyncio.Semaphore, thinking: bool = True) -> dict:
    async with semaphore:
        started = time.time()
        for attempt in range(3):
            try:
                async with session.post(f"{endpoint}/chat/completions", json={
                        "model": model, "messages": messages, "max_tokens": max_tokens,
                        "temperature": temperature, "top_p": 0.95,
                        "chat_template_kwargs": {"enable_thinking": thinking}},
                        timeout=aiohttp.ClientTimeout(total=1800)) as response:
                    data = await response.json()
                message = data["choices"][0]["message"]
                return {"content": message.get("content") or "", "reasoning": message.get("reasoning") or "",
                        "usage": data.get("usage", {}), "seconds": time.time() - started,
                        "finish_reason": data["choices"][0].get("finish_reason")}
            except Exception as error:  # noqa: BLE001 - retried, then recorded as a failed answer
                last = repr(error)
                await asyncio.sleep(5 * (attempt + 1))
        return {"content": "", "reasoning": "", "error": last, "seconds": time.time() - started}


def pick_rollouts(files: list[Path], count: int, context: int, seed: int) -> list[tuple[Path, int]]:
    rng = np.random.default_rng(seed)
    chosen = []
    for index in rng.permutation(len(files)):
        with np.load(files[index]) as data:
            length = data["state"].shape[0]
        starts = start_frames(length, context, max(HORIZONS), 20)
        if len(starts):
            chosen.append((files[index], int(rng.choice(starts))))
        if len(chosen) == count:
            break
    return chosen


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in ("state", "input", "action", "character", "stage")}


def score(prediction: list[dict] | None, replay: dict, start: int, h: int) -> dict:
    """Position error (mean over players), damage error, action match; None when unparsed."""
    if prediction is None:
        return None
    truth = replay["state"][start + h]
    position = np.mean([np.hypot(p["x"] - truth[i, 0], p["y"] - truth[i, 1]) for i, p in enumerate(prediction)])
    damage = np.mean([abs(p["percent"] - truth[i, 4]) for i, p in enumerate(prediction)])
    action = np.mean([p.get("action") == name_of(ActionState, replay["action"][start + h, i])
                      for i, p in enumerate(prediction)])
    return {"position": float(position), "percent": float(damage), "action": float(action)}


def array_prediction(state: np.ndarray, action: np.ndarray | None) -> list[dict]:
    return [{"x": float(state[p, 0]), "y": float(state[p, 1]), "percent": float(state[p, 4]),
             "action": name_of(ActionState, action[p]) if action is not None else None} for p in range(2)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, action="append", required=True)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--rollouts", type=int, default=200)
    parser.add_argument("--history", type=int, default=30, help="Frames of state history shown to the LLM")
    parser.add_argument("--variants", nargs="+", default=["nothink-0", "nothink-3", "think-0"],
                        help="LLM settings as <think|nothink>-<worked examples in the prompt>")
    parser.add_argument("--endpoint", default="http://localhost:6000/v1")
    parser.add_argument("--model", default="nvidia/nemotron-3.5-super-vl-120b-a12b")
    parser.add_argument("--max-tokens", type=int, default=64000, help="Including reasoning tokens")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = pick_rollouts(discover_split_files(args.processed, "test"), args.rollouts, 60, args.seed)
    variants = [(v.split("-")[0] == "think", int(v.split("-")[1])) for v in args.variants]
    examples = pick_rollouts(discover_split_files(args.processed, "train"), max(s for _, s in variants), 60, args.seed + 1)
    replays = {path: load(path) for path, _ in test + examples}

    # Trained world models and baselines on exactly these rollouts.
    predictions: dict[str, list] = {}
    for path in args.world_model:
        world = load_world_model(path, device)
        for context in sorted({60, args.history}):
            name = f"{path.parent.name}" + ("" if context == 60 else f"@{context}f")
            rows = []
            for replay_path, start in test:
                out = model_rollout(world.model, replays[replay_path], np.array([start]), device, world.mean, world.std,
                                    context, HORIZONS, world.delta_scale, world.kinematic, world.input_next)
                rows.append({h: array_prediction(out[h][0][0], out[h][1][0]) for h in HORIZONS})
            predictions[name] = rows
    for name, rule in (("copy_last", copy_last), ("constant_velocity", constant_velocity)):
        rows = []
        for replay_path, start in test:
            replay = replays[replay_path]
            out = baseline_rollout(replay["state"][start], None, rule, HORIZONS)
            rows.append({h: array_prediction(out[h], replay["action"][start] if name == "copy_last" else None)
                         for h in HORIZONS})
        predictions[name] = rows

    # LLM: the inputs shown are the ones read on each frame (Melee applies an input in the same frame).
    async def run_llm(thinking: bool, shots: int) -> list:
        demo = []
        for path, start in examples[:shots]:
            demo += [{"role": "user", "content": build_problem(replays[path], start, args.history, 1)},
                     {"role": "assistant", "content": json.dumps(answer_of(replays[path], start))}]
        semaphore = asyncio.Semaphore(args.concurrency)
        async with aiohttp.ClientSession() as session:
            tasks = [ask(session, args.endpoint, args.model,
                         [{"role": "system", "content": SYSTEM}, *demo,
                          {"role": "user", "content": build_problem(replays[path], start, args.history, 1)}],
                         args.max_tokens if thinking else 4000, args.temperature, semaphore, thinking)
                     for path, start in test]
            return await asyncio.gather(*tasks)

    responses_path = args.output.with_suffix(".responses.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with responses_path.open("w") as log:
        for (thinking, shots), variant in zip(variants, args.variants):
            started = time.time()
            replies = asyncio.run(run_llm(thinking, shots))
            name = f"llm_{variant}"
            predictions[name] = [parse_answer(reply["content"]) for reply in replies]
            for (path, start), reply, parsed in zip(test, replies, predictions[name]):
                log.write(json.dumps({"method": name, "replay": path.stem, "start": start, "parsed": parsed is not None,
                                      **reply}) + "\n")
                log.flush()
            print(f"{name}: {sum(p is not None for p in predictions[name])}/{len(test)} parsed in "
                  f"{time.time() - started:.0f}s", flush=True)

    # Score. Unparsed LLM answers fall back to copy-last (reported separately as the parse rate).
    summary = {"rollouts": len(test), "history": args.history, "model": args.model, "variants": args.variants,
               "methods": {}, "paired_vs_first_world_model": {}}
    reference = args.world_model[0].parent.name
    per_item = {}
    for name, rows in predictions.items():
        parsed = [row is not None for row in rows]
        result = {"parse_rate": float(np.mean(parsed))}
        for h in HORIZONS:
            scores = [score(row[h] if row is not None else predictions["copy_last"][i][h], replays[test[i][0]], test[i][1], h)
                      for i, row in enumerate(rows)]
            for metric in ("position", "percent", "action"):
                values = np.array([s[metric] for s in scores])
                per_item[(name, h, metric)] = values
                result[f"{metric}_{h}"] = bootstrap(values)
        summary["methods"][name] = result
    for name in predictions:
        if name == reference:
            continue
        summary["paired_vs_first_world_model"][name] = {
            f"position_{h}": paired(per_item[(name, h, "position")], per_item[(reference, h, "position")])
            for h in HORIZONS}
    summary["per_rollout"] = {f"{name}|{h}|{metric}": values.tolist() for (name, h, metric), values in per_item.items()}
    summary["rollout_ids"] = [[path.stem, start] for path, start in test]
    args.output.write_text(json.dumps(summary, indent=2))
    for name, result in summary["methods"].items():
        print(f"{name:45s} parsed {result['parse_rate']:.2f} " + " ".join(
            f"pos@{h} {result[f'position_{h}']['mean']:6.2f} act@{h} {result[f'action_{h}']['mean']:.2f}" for h in HORIZONS))


if __name__ == "__main__":
    main()
