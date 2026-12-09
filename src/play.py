"""Play against, watch, or check the dream in a browser.

    CUDA_VISIBLE_DEVICES=4 python -m src.play --world-model runs/<wm>/best.pt \
        --policy runs/policy_20k/best.pt --agent runs/<agent>/latest.pt --port 8765
    # then open http://localhost:8765 (remote desktop) or <code-server address>/proxy/8765/

Every round starts from a real moment in a real replay (validation split): the world model and any
AI read the previous second of real play, then each side is driven by one of:
- human:  your keyboard or gamepad,
- rl:     the RL agent,
- bc:     the behavior-cloned (imitation) policy,
- record: the real player's recorded inputs from the replay.

Modes:
- play:  you (player 1) vs the RL agent. The round ends at the first KO (respawns are not modelled).
- ai:    RL agent vs imitation policy, ends at the first KO, then a new round starts.
- watch: both sides replay the real recorded inputs, and the real characters are drawn as dashed
         outlines ("ghosts") next to the dream's prediction, to check the world model by eye.
         Each clip lasts 10 seconds.

Every frame (60 per second) the server feeds both inputs to the world model and sends its
predicted frame. Nothing runs the real game.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import torch
from aiohttp import WSMsgType, web

from src.dataset import discover_split_files, load_replay
from src.dynamics import next_state
from src.eval import GAME_START_FRAME
from src.imagine import knocked_out, load_policy, load_world_model
from src.policy import MeleePolicy, sample_controller

try:
    from slippi.id import ActionState, CSSCharacter, Stage
except ImportError:  # names are cosmetic
    ActionState = CSSCharacter = Stage = None

STOCKS = 10
PAGE = Path(__file__).with_name("play.html")
CLIP_FRAMES = 600
MODES = {
    "play": ("human", "rl"),
    "ai": ("rl", "bc"),
    "watch": ("record", "record"),
}
LABELS = {"human": "You", "rl": "RL agent", "bc": "Imitation", "record": "Real player"}


def enum_name(enum, value: int) -> str:
    try:
        return enum(int(value)).name
    except Exception:
        return str(int(value))


class DreamGame:
    """One session. Player 0 and player 1 are each driven by a source (see module docstring)."""

    def __init__(self, world, policies: dict[str, MeleePolicy], replays: list[dict], device, mode: str = "play",
                 context: int = 60, temperature: float = 1.0):
        self.world, self.policies, self.replays, self.device = world, policies, replays, device
        self.context, self.temperature = context, temperature
        self.mode = mode if mode in MODES else "play"
        self.sources = tuple(source if source in ("human", "record") or source in policies else "bc"
                             for source in MODES[self.mode])

    def view(self, player: int, state, action, own_input):
        """Inputs to a policy playing `player`: the agent is always index 0 of what it sees."""
        if player == 0:
            return state, action, own_input, self.character, self.stage
        return state.flip(2), action.flip(2), own_input, self.character.flip(1), self.stage

    @torch.no_grad()
    def reset(self) -> dict:
        context, device, world = self.context, self.device, self.world
        replay = random.choice(self.replays)
        length = replay["state"].shape[0]
        first = GAME_START_FRAME + context
        start = random.randrange(first, max(first + 1, length - CLIP_FRAMES))
        stop = min(length, start + CLIP_FRAMES)
        window = slice(start - context, stop)
        self.real = torch.from_numpy(replay["state"][window]).float().to(device)[None]  # raw [1, L, 2, 12]
        self.recorded = torch.from_numpy(replay["input"][window]).float().to(device)[None]
        actions = torch.from_numpy(replay["action"][window]).long().to(device)[None]
        self.character = torch.from_numpy(replay["character"].astype("int64")).to(device)[None]
        self.stage = torch.from_numpy(replay["stage"].astype("int64")).to(device).reshape(1, 1)
        state = (self.real - world.mean) / world.std

        offset = 1 if world.input_next else 0
        self.world_hidden = world.model(state[:, :context - 1], self.recorded[:, offset:context - 1 + offset],
                                        action=actions[:, :context - 1], character=self.character,
                                        stage=self.stage)["hidden"]
        self.outputs = {}
        for player, source in enumerate(self.sources):
            if source in self.policies:
                self.outputs[player] = self.policies[source](*self.view(
                    player, state[:, :context], actions[:, :context], self.recorded[:, :context, player]))
        self.current = state[:, context - 1:context]
        self.current_action = actions[:, context - 1:context]
        self.real_actions = actions
        self.previous_inputs = self.recorded[:, context - 1:context]
        self.frame = 0
        self.over = None
        return self.snapshot()

    def choose(self, player: int, human_input: list[float]) -> torch.Tensor:
        source = self.sources[player]
        if source == "human":
            return torch.tensor(human_input, dtype=torch.float32, device=self.device).reshape(1, 1, 12)
        if source == "record":
            index = min(self.context + self.frame, self.recorded.shape[1] - 1)
            return self.recorded[:, index:index + 1, player]
        return sample_controller(self.outputs[player], self.temperature)[:, -1:]

    @torch.no_grad()
    def step(self, human_input: list[float]) -> dict:
        if self.over:
            return self.snapshot()
        world = self.world
        chosen = [self.choose(player, human_input) for player in range(2)]
        inputs = torch.stack(chosen, dim=2)  # [1, 1, 2, 12]
        output = world.model(self.current, inputs if world.input_next else self.previous_inputs, self.world_hidden,
                             action=self.current_action, character=self.character, stage=self.stage)
        self.world_hidden = output["hidden"]
        following = next_state(self.current, output["state_delta"], world.mean, world.std, world.delta_scale,
                               world.kinematic).clamp(-20, 20)
        following_action = output["action_logits"].argmax(-1)
        before = (self.current[0, 0] * world.std + world.mean)[:, STOCKS].round()
        after = (following[0, 0] * world.std + world.mean)[:, STOCKS].round()
        lost = ((before - after) > 0) | (knocked_out(self.current_action[0, 0], following_action[0, 0]) > 0)
        self.current, self.current_action, self.previous_inputs = following, following_action, inputs
        for player, policy_output in self.outputs.items():
            self.outputs[player] = self.policies[self.sources[player]](
                *self.view(player, self.current, self.current_action, chosen[player]), hidden=policy_output["hidden"])
        self.frame += 1
        if self.mode == "watch":
            if self.context + self.frame >= self.real.shape[1] - 1:
                self.over = "clip_end"
        elif bool(lost.any()):
            self.over = "p0_ko" if bool(lost[0]) else "p1_ko"  # pN_ko: player N was KO'd
        return self.snapshot()

    def describe(self, raw: list[list[float]], actions: list[int]) -> list[dict]:
        characters = self.character[0].tolist()
        players = []
        for player in range(2):
            fields = raw[player]
            players.append({
                "x": fields[0], "y": fields[1], "percent": max(0.0, fields[4]), "shield": fields[5],
                "facing": 1 if fields[6] >= 0 else -1, "jumps": round(fields[7]), "hitstun": fields[8],
                "stocks": round(fields[10]), "airborne": fields[11] > 0.5,
                "action": enum_name(ActionState, actions[player]) if ActionState else str(actions[player]),
                "character": enum_name(CSSCharacter, characters[player]) if CSSCharacter else str(characters[player]),
                "label": LABELS[self.sources[player]],
            })
        return players

    def snapshot(self) -> dict:
        raw = (self.current[0, 0] * self.world.std + self.world.mean).tolist()
        players = self.describe(raw, self.current_action[0, 0].tolist())
        ghost, drift = None, None
        if self.mode == "watch":
            index = min(self.context - 1 + self.frame, self.real.shape[1] - 1)
            ghost = self.describe(self.real[0, index].tolist(), self.real_actions[0, index].tolist())
            drift = sum(((p["x"] - g["x"]) ** 2 + (p["y"] - g["y"]) ** 2) ** 0.5 for p, g in zip(players, ghost)) / 2
        stage = int(self.stage.reshape(-1)[0])
        return {"type": "frame", "mode": self.mode, "frame": self.frame, "players": players, "ghost": ghost,
                "drift": drift, "stage": stage, "stage_name": enum_name(Stage, stage) if Stage else str(stage),
                "over": self.over}


def build_app(game_factory) -> web.Application:
    async def index(_request):
        return web.FileResponse(PAGE)

    async def socket(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        game = game_factory(request.query.get("mode", "play"))
        latest = [0.0] * 12
        paused = False
        await ws.send_str(json.dumps(game.reset()))

        async def receive():
            nonlocal latest, paused
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    continue
                data = json.loads(message.data)
                if data.get("type") == "input":
                    latest = [float(v) for v in data["input"]][:12]
                elif data.get("type") == "reset":
                    await ws.send_str(json.dumps(game.reset()))
                elif data.get("type") == "pause":
                    paused = not paused

        receiver = asyncio.create_task(receive())
        next_tick = time.perf_counter()
        idle_after_over = 0
        try:
            while not ws.closed and not receiver.done():
                next_tick += 1 / 60
                if not paused:
                    if not game.over:
                        await ws.send_str(json.dumps(game.step(latest)))
                    elif game.mode != "play":
                        idle_after_over += 1
                        if idle_after_over >= 90:  # watching: start the next round after 1.5 s
                            idle_after_over = 0
                            await ws.send_str(json.dumps(game.reset()))
                await asyncio.sleep(max(0.0, next_tick - time.perf_counter()))
                if next_tick < time.perf_counter() - 0.5:  # fell far behind: do not try to catch up
                    next_tick = time.perf_counter()
        finally:
            receiver.cancel()
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", socket)
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True, help="Behavior-cloned policy (imitation AI)")
    parser.add_argument("--agent", type=Path, help="RL agent checkpoint (src.train_agent latest.pt)")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-replays", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    world = load_world_model(args.world_model, device)
    policies = {"bc": load_policy(args.policy, device).eval()}
    if args.agent:
        rl = load_policy(args.policy, device).eval()
        rl.load_state_dict(torch.load(args.agent, map_location=device, weights_only=True)["agent"])
        policies["rl"] = rl
    files = discover_split_files(args.processed, args.split)[:args.max_replays]
    replays = [replay for replay in map(load_replay, files)
               if replay["state"].shape[0] > GAME_START_FRAME + 60 + CLIP_FRAMES]
    print(f"{len(replays)} replays; open http://{args.host}:{args.port}", flush=True)
    web.run_app(build_app(lambda mode: DreamGame(world, policies, replays, device, mode, temperature=args.temperature)),
                host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
