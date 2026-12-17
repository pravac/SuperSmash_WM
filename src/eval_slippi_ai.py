"""Released slippi-ai (Phillip) agents in our replay-opponent test, inside our world model.

Same 512 test episodes as src/llm_player.py: 60 real frames of history, then 180 dreamed frames in which
the opponent replays the recorded human inputs and our side is played by a slippi-ai agent every frame.
The agent runs in its own process (src/slippi_ai_server.py, slippi-ai's own environment) with slippi-ai's
own reaction delay (18-21 frames), observation filter and controller decoding. It first watches the 60
real frames, so its delay queue holds real decisions when the dream starts.

Our state maps onto slippi-ai's observation field by field (position, percent, facing, action state,
jumps left, shield, on ground, both controllers, character, stage); it lacks invulnerability (sent as
False), items/projectiles and Nana. Results are paired per episode with every row of
runs/llm_player/nemotron.json, on the episodes whose character the agent plays.

    python -m src.eval_slippi_ai --world-model runs/<wm>/best.pt \\
        --model runs/slippi_ai_models/onnx_models/super-gm.onnx --output runs/slippi_ai/super-gm.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from src.dynamics import next_state
from src.imagine import checkpoint_delay, imagine, load_policy, load_world_model, reward
from src.policy import MeleePolicy
from src.llm_player_rl import KEYS, test_batch
from src.llm_world import name_of
from src.stats import bootstrap, paired

try:
    from slippi.id import CSSCharacter, Stage
except ImportError:  # pragma: no cover
    CSSCharacter = Stage = None

ROOT = Path(__file__).resolve().parents[1]
# libmelee's internal ids for py-slippi's character-select and stage ids (generated from melee.enums).
MELEE_CHARACTER = {"CAPTAIN_FALCON": 2, "DONKEY_KONG": 3, "FOX": 1, "GAME_AND_WATCH": 24, "KIRBY": 4, "BOWSER": 5,
                   "LINK": 6, "LUIGI": 17, "MARIO": 0, "MARTH": 18, "MEWTWO": 16, "NESS": 8, "PEACH": 9,
                   "PIKACHU": 12, "ICE_CLIMBERS": 10, "JIGGLYPUFF": 15, "SAMUS": 13, "YOSHI": 14, "ZELDA": 19,
                   "SHEIK": 7, "FALCO": 22, "YOUNG_LINK": 20, "DR_MARIO": 21, "ROY": 26, "PICHU": 23, "GANONDORF": 25}
MELEE_STAGE = {"FOUNTAIN_OF_DREAMS": 8, "POKEMON_STADIUM": 18, "YOSHIS_STORY": 6, "DREAM_LAND_N64": 26,
               "BATTLEFIELD": 24, "FINAL_DESTINATION": 25}
MELEE_NAME = {"CAPTAIN_FALCON": "CPTFALCON", "DONKEY_KONG": "DK", "GAME_AND_WATCH": "GAMEANDWATCH",
              "ICE_CLIMBERS": "POPO", "YOUNG_LINK": "YLINK", "DR_MARIO": "DOC"}


class Server:
    def __init__(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "third_party" / "slippi-ai") + ":" + str(ROOT))
        self.process = subprocess.Popen([str(ROOT / ".venv_slippi_ai" / "bin" / "python"), "-m", "src.slippi_ai_server"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=ROOT)

    def call(self, message: dict) -> dict:
        data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        self.process.stdin.write(struct.pack("<Q", len(data)) + data)
        self.process.stdin.flush()
        (size,) = struct.unpack("<Q", self.process.stdout.read(8))
        return pickle.loads(self.process.stdout.read(size))

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()


def observation(raw: np.ndarray, action: np.ndarray, controller: np.ndarray, characters: np.ndarray,
                stages: np.ndarray) -> dict:
    """Our raw state [N, 2, 12], action [N, 2], controllers [N, 2, 12] -> slippi-ai fields, our side = p0."""
    obs = {"stage": stages}
    for player, p in ((0, "p0"), (1, "p1")):
        s, pad = raw[:, player], controller[:, player]
        obs.update({
            f"{p}.x": s[:, 0], f"{p}.y": s[:, 1], f"{p}.percent": np.clip(np.round(s[:, 4]), 0, 999),
            f"{p}.shield_strength": np.clip(s[:, 5], 0, 60), f"{p}.facing": s[:, 6] >= 0,
            f"{p}.jumps_left": np.clip(np.round(s[:, 7]), 0, 6), f"{p}.on_ground": s[:, 11] < 0.5,
            f"{p}.action": np.clip(action[:, player], 0, 65535), f"{p}.invulnerable": np.zeros(len(s), bool),
            f"{p}.character": characters[:, player],
            f"{p}.main_x": (pad[:, 0] + 1) / 2, f"{p}.main_y": (pad[:, 1] + 1) / 2,
            f"{p}.c_x": (pad[:, 2] + 1) / 2, f"{p}.c_y": (pad[:, 3] + 1) / 2, f"{p}.shoulder": pad[:, 4]})
        for index, button in enumerate("ABXYZLR"):
            obs[f"{p}.button.{button}"] = pad[:, 5 + index] > 0.5
    return obs


def our_controller(output: dict) -> np.ndarray:
    """slippi-ai controller (0..1 sticks) -> our 12-value input."""
    sticks = np.concatenate([output["main"], output["c"]], axis=1) * 2 - 1
    return np.concatenate([sticks, output["shoulder"][:, None], output["buttons"][:, :7].astype(np.float32)], axis=1)


@torch.no_grad()
def play(world, server: Server, batch: dict, context: int, horizon: int, device, active: np.ndarray,
         characters: np.ndarray, stages: np.ndarray, commit: int = 0) -> dict:
    """Same stepping and reward as src/llm_player.play(), with a slippi-ai agent on our side every frame."""
    count = batch["state"].shape[0]
    real_raw = batch["state"].numpy()
    real_action = batch["action"].numpy()
    real_input = batch["input"].numpy()
    # Let the agent watch the real history (its outputs there are discarded).
    for frame in range(context - 1):
        server.call({"cmd": "step", "obs": observation(real_raw[:, frame], real_action[:, frame], real_input[:, frame],
                                                       characters, stages),
                     "reset": np.full(count, frame == 0), "active": active})

    state = (batch["state"].to(device) - world.mean) / world.std
    controller = batch["input"].to(device)
    action = batch["action"].to(device).long()
    character, stage = batch["character"].to(device), batch["stage"].to(device)
    offset = 1 if world.input_next else 0
    hidden = world.model(state[:, :context - 1], controller[:, offset:context - 1 + offset],
                         action=action[:, :context - 1], character=character, stage=stage)["hidden"]
    last = slice(context - 1, context)
    current, current_action, previous_inputs = state[:, last], action[:, last], controller[:, last]
    alive = torch.ones(count, device=device)
    totals = {key: torch.zeros(count, device=device) for key in KEYS}
    for step in range(horizon):
        raw = (current[:, 0] * world.std + world.mean).cpu().numpy()
        output = server.call({"cmd": "step", "obs": observation(raw, current_action[:, 0].cpu().numpy(),
                                                                previous_inputs[:, 0].cpu().numpy(), characters, stages),
                              "reset": np.zeros(count, bool), "active": active & (alive.cpu().numpy() > 0)})
        held = torch.tensor(our_controller(output), device=device, dtype=torch.float32)[:, None]
        if step < commit:  # as for our delayed policies: inputs already committed before the dream started
            held = controller[:, context + step:context + step + 1, 0]
        inputs = torch.stack([held, controller[:, context + step:context + step + 1, 1]], dim=2)
        world_input = inputs if world.input_next else previous_inputs
        out = world.model(current, world_input, hidden, action=current_action, character=character, stage=stage)
        hidden = out["hidden"]
        following = next_state(current, out["state_delta"], world.mean, world.std, world.delta_scale,
                               world.kinematic).clamp(-20, 20)
        following_action = out["action_logits"].argmax(-1)
        value, damage, lost = reward(current[:, 0] * world.std + world.mean, following[:, 0] * world.std + world.mean,
                                     current_action[:, 0], following_action[:, 0], 0.01, 1.0)
        totals["return"] += value * alive
        totals["damage_dealt"] += damage[:, 1] * alive
        totals["damage_taken"] += damage[:, 0] * alive
        totals["stocks_taken"] += lost[:, 1] * alive
        totals["stocks_lost"] += lost[:, 0] * alive
        alive = alive * (lost.sum(-1) == 0).float()
        current, current_action, previous_inputs = following, following_action, inputs
    return {key: value.cpu().numpy() for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", default=[], help="slippi-ai .onnx file(s)")
    parser.add_argument("--policy", type=Path, action="append", default=[],
                        help="Our behavior-cloning (best.pt) or RL (latest.pt) checkpoint(s), on the same episodes")
    parser.add_argument("--bc", type=Path, default=Path("runs/policy_full/best.pt"), help="KL reference for --policy")
    parser.add_argument("--slow-down", type=int, default=0, help="Apply our policies' decisions this many frames late")
    parser.add_argument("--no-commit", action="store_true",
                        help="Let slippi-ai's first `delay` dream frames use its own queued decisions (default: the "
                             "human's committed inputs, like our delayed policies)")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--reference", type=Path, default=Path("runs/llm_player/nemotron.json"))
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--no-reference", action="store_true",
                        help="Skip pairing with --reference (use with another world model or episode count)")
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)
    world = load_world_model(args.world_model, device)
    batch = test_batch(args.processed, args.context, args.horizon, args.episodes)
    names = [[name_of(CSSCharacter, c) for c in row] for row in batch["character"].tolist()]
    characters = np.array([[MELEE_CHARACTER.get(n, 0) for n in row] for row in names], dtype=np.int64)
    stages = np.array([MELEE_STAGE.get(name_of(Stage, s), 0) for s in batch["stage"].reshape(-1).tolist()], np.int64)
    reference = json.loads(args.reference.read_text())
    if args.no_reference or len(next(iter(reference["per_episode"].values()))["return"]) != args.episodes:
        reference = {"per_episode": {}}  # other world model or episode count: nothing to pair with

    summary = {"episodes": args.episodes, "horizon": args.horizon, "methods": {}, "per_episode": {}}
    if args.output.exists():
        summary = json.loads(args.output.read_text())
    bc = load_policy(args.bc, device).eval()
    for path in args.policy:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        policy = MeleePolicy(**checkpoint["model_config"]).to(device).eval()
        policy.load_state_dict(checkpoint.get("agent", checkpoint.get("model")))
        policy.delay = policy.trained_delay = checkpoint_delay(checkpoint)
        policy.delay += args.slow_down
        recorded = batch["input"][:, args.context:args.context + args.horizon, 1].to(device)
        with torch.no_grad():
            rollout = imagine(world, policy, bc, batch, args.context, args.horizon, device, 1.0, 1.0, 0.01, 1.0,
                              opponent_inputs=recorded)
        result = {"return": rollout["reward"].sum(1).cpu().numpy(),
                  **{key: rollout[key].sum(1).cpu().numpy() for key in KEYS if key != "return"}}
        name = f"ours:{path.parent.name}:delay{policy.delay}"
        method = {key: bootstrap(result[key]) for key in KEYS}
        method.update(episodes=len(result["return"]), delay=policy.delay, trained_delay=policy.trained_delay)
        method["paired_return_minus"] = {other: paired(result["return"], np.array(reference["per_episode"][other]["return"]))
                                         for other in reference["per_episode"]}
        summary["methods"][name] = method
        summary["per_episode"][name] = {key: np.round(result[key], 5).tolist() for key in KEYS}
        print(f"{name}: return {method['return']['mean']:+.4f} [{method['return']['low']:+.4f}, "
              f"{method['return']['high']:+.4f}] taken {method['stocks_taken']['mean']:.3f} "
              f"lost {method['stocks_lost']['mean']:.3f}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))
    for model in args.model:
        started = time.time()
        server = Server()
        info = server.call({"cmd": "init", "model": str(model), "count": args.episodes})
        supported = set(info["characters"])
        active = np.array([MELEE_NAME.get(row[0], row[0]) in supported for row in names])
        result = play(world, server, batch, args.context, args.horizon, device, active, characters, stages,
                      0 if args.no_commit else info["delay"])
        server.close()
        index = np.flatnonzero(active)
        name = f"slippi_ai:{model.stem}"
        method = {key: bootstrap(result[key][index]) for key in KEYS}
        method.update(episodes=int(len(index)), delay=info["delay"], characters=info["characters"],
                      seconds=time.time() - started)
        method["paired_return_minus"] = {
            other: paired(result["return"][index], np.array(reference["per_episode"][other]["return"])[index])
            for other in reference["per_episode"]}
        method["episode_index"] = index.tolist()
        summary["methods"][name] = method
        summary["per_episode"][name] = {key: np.round(result[key][index], 5).tolist() for key in KEYS}
        print(f"{name}: delay {info['delay']}, {len(index)} episodes, return {method['return']['mean']:+.4f} "
              f"[{method['return']['low']:+.4f}, {method['return']['high']:+.4f}] taken "
              f"{method['stocks_taken']['mean']:.3f} lost {method['stocks_lost']['mean']:.3f} "
              f"in {method['seconds']:.0f}s", flush=True)
        for other, diff in method["paired_return_minus"].items():
            print(f"   minus {other:32s} {diff['difference']:+.4f} [{diff['difference_low']:+.4f}, {diff['difference_high']:+.4f}]")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
