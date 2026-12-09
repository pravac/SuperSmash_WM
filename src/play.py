"""Play against the AI inside the dream, in a browser.

    CUDA_VISIBLE_DEVICES=4 python -m src.play --world-model runs/<wm>/best.pt \
        --agent runs/agent_v1/latest.pt --policy runs/policy_20k/best.pt --port 8765
    # on your laptop:  ssh -L 8765:localhost:8765 <this machine>   then open http://localhost:8765

Each round starts from a real moment in a real replay (validation split): the world model and the
AI read the previous second of real play, then you take over player 1 and the AI plays player 2.
Every frame (60 per second) the server takes your latest input and the AI's sampled input, and the
world model predicts the next frame. Nothing runs the real game.

The round ends at the first stock lost: the world model was not trained on respawns.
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

from src.dataset import discover_split_files
from src.dynamics import next_state
from src.imagine import knocked_out, load_policy, load_world_model
from src.policy import MeleePolicy, sample_controller
from src.train_agent import in_game_dataset

try:
    from slippi.id import ActionState, CSSCharacter, Stage
except ImportError:  # names are cosmetic
    ActionState = CSSCharacter = Stage = None

STOCKS = 10
PAGE = Path(__file__).with_name("play.html")


def enum_name(enum, value: int) -> str:
    try:
        return enum(int(value)).name
    except Exception:
        return str(int(value))


class DreamGame:
    """One player-vs-AI session. The human is player 0; the AI sees the swapped view as its own."""

    def __init__(self, world, ai: MeleePolicy, dataset, device, context: int = 60, temperature: float = 1.0):
        self.world, self.ai, self.dataset, self.device = world, ai, dataset, device
        self.context, self.temperature = context, temperature

    @torch.no_grad()
    def reset(self, index: int | None = None) -> dict:
        index = random.randrange(len(self.dataset)) if index is None else index
        item = self.dataset[index]
        device, world, context = self.device, self.world, self.context
        state = ((item["state"].to(device) - world.mean) / world.std)[None]  # [1, T, 2, 12]
        controller = item["input"].to(device)[None]
        action = item["action"].to(device).long()[None]
        self.character = item["character"].to(device)[None]
        self.stage = item["stage"].to(device)[None]
        offset = 1 if world.input_next else 0
        self.world_hidden = world.model(state[:, :context - 1], controller[:, offset:context - 1 + offset],
                                        action=action[:, :context - 1], character=self.character,
                                        stage=self.stage)["hidden"]
        ai_out = self.ai(state[:, :context].flip(2), action[:, :context].flip(2), controller[:, :context, 1],
                         self.character.flip(1), self.stage)
        self.ai_out = ai_out
        self.current = state[:, context - 1:context]
        self.current_action = action[:, context - 1:context]
        self.previous_inputs = controller[:, context - 1:context]
        self.frame = 0
        self.over = None
        return self.snapshot()

    @torch.no_grad()
    def step(self, human_input: list[float]) -> dict:
        if self.over:
            return self.snapshot()
        world = self.world
        human = torch.tensor(human_input, dtype=torch.float32, device=self.device).reshape(1, 1, 12)
        ai_input = sample_controller(self.ai_out, self.temperature)[:, -1:]
        inputs = torch.stack([human, ai_input], dim=2)  # [1, 1, 2, 12]
        output = world.model(self.current, inputs if world.input_next else self.previous_inputs, self.world_hidden,
                             action=self.current_action, character=self.character, stage=self.stage)
        self.world_hidden = output["hidden"]
        following = next_state(self.current, output["state_delta"], world.mean, world.std, world.delta_scale,
                               world.kinematic).clamp(-20, 20)
        before = (self.current[0, 0] * world.std + world.mean)[:, STOCKS].round()
        after = (following[0, 0] * world.std + world.mean)[:, STOCKS].round()
        following_action = output["action_logits"].argmax(-1)
        ko = knocked_out(self.current_action[0, 0], following_action[0, 0]) > 0
        self.current, self.previous_inputs = following, inputs
        self.current_action = following_action
        self.ai_out = self.ai(self.current.flip(2), self.current_action.flip(2), ai_input,
                              self.character.flip(1), self.stage, hidden=self.ai_out["hidden"])
        self.frame += 1
        lost = ((before - after) > 0) | ko
        if bool(lost.any()):
            self.over = "ai" if bool(lost[0]) else "you"
        return self.snapshot()

    def snapshot(self) -> dict:
        raw = (self.current[0, 0] * self.world.std + self.world.mean).tolist()
        actions = self.current_action[0, 0].tolist()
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
            })
        stage = int(self.stage.reshape(-1)[0])
        return {"type": "frame", "frame": self.frame, "players": players, "stage": stage,
                "stage_name": enum_name(Stage, stage) if Stage else str(stage), "over": self.over}


def build_app(game_factory) -> web.Application:
    async def index(_request):
        return web.FileResponse(PAGE)

    async def socket(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        game = game_factory()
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
        try:
            while not ws.closed and not receiver.done():
                next_tick += 1 / 60
                if not paused and not game.over:
                    await ws.send_str(json.dumps(game.step(latest)))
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
    parser.add_argument("--policy", type=Path, required=True, help="Behavior-cloned policy (model config; AI if no --agent)")
    parser.add_argument("--agent", type=Path, help="RL agent checkpoint; plays instead of the behavior-cloned policy")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-replays", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    world = load_world_model(args.world_model, device)
    ai = load_policy(args.policy, device).eval()
    if args.agent:
        checkpoint = torch.load(args.agent, map_location=device, weights_only=True)
        ai.load_state_dict(checkpoint["agent"])
    dataset = in_game_dataset(discover_split_files(args.processed, args.split)[:args.max_replays], 60)
    print(f"{len(dataset)} starting positions; open http://{args.host}:{args.port}", flush=True)
    web.run_app(build_app(lambda: DreamGame(world, ai, dataset, device, temperature=args.temperature)),
                host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
