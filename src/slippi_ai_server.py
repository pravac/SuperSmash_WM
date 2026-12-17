"""Runs released slippi-ai (Phillip) ONNX agents for src/eval_slippi_ai.py, one agent per episode.

Lives in its own environment (.venv_slippi_ai, with third_party/slippi-ai on PYTHONPATH) because
slippi-ai's dependencies differ from ours. Talks over stdin/stdout with length-prefixed pickles:

    {"cmd": "init", "model": path, "count": N, "name": optional nametag}
    {"cmd": "step", "obs": {field: array[N]}, "reset": bool[N], "active": bool[N]}
        -> {"main": [N, 2], "c": [N, 2], "shoulder": [N], "buttons": [N, 8]}   (libmelee ranges, 0..1 sticks)

Each agent is slippi-ai's own DelayedAgent (its reaction delay queue, observation filter, name code and
rating come from the model file). All agents share one onnxruntime session, which is thread-safe.
"""

from __future__ import annotations

import pickle
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime

_sessions: dict = {}
_original_session = onnxruntime.InferenceSession


def _shared_session(model, options=None, providers=None, **kwargs):
    """One CPU session per model, shared by every agent (and by every thread)."""
    key = id(model)
    if key not in _sessions:
        options = options or onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        _sessions[key] = _original_session(model, options, providers=["CPUExecutionProvider"])
    return _sessions[key]


onnxruntime.InferenceSession = _shared_session

import melee  # noqa: E402
from slippi_ai import eval_lib, onnx_policies, utils  # noqa: E402
from slippi_ai.types import Game, reify_tuple_type  # noqa: E402

PLAYER_FIELDS = ("percent", "facing", "x", "y", "action", "invulnerable", "character", "jumps_left",
                 "shield_strength", "on_ground")


def read():
    header = sys.stdin.buffer.read(8)
    if len(header) < 8:
        return None
    (size,) = struct.unpack("<Q", header)
    return pickle.loads(sys.stdin.buffer.read(size))


def write(message) -> None:
    data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    sys.stdout.buffer.write(struct.pack("<Q", len(data)) + data)
    sys.stdout.buffer.flush()


class Agents:
    def __init__(self, model: str, count: int, name: str | None):
        state = onnx_policies.load_state_from_disk(model)
        if name is None and not eval_lib.get_name_from_rl_state(state):
            name = next(iter(state["name_map"]), None)
        self.agents = [eval_lib.build_delayed_agent(state, console_delay=0, name=name, batch_size=1,
                                                    providers=["CPUExecutionProvider"], cuda_graph=False)
                       for _ in range(count)]
        self.template = utils.map_nt(lambda dtype: np.zeros([1], dtype), reify_tuple_type(Game))
        self.pool = ThreadPoolExecutor(64)
        self.delay = self.agents[0].delay
        self.characters = [c.name for c in eval_lib.AgentSummary.from_state(state).characters]

    def game(self, obs: dict, i: int):
        players = {}
        for p in ("p0", "p1"):
            base = getattr(self.template, p)
            fields = {f: np.asarray([obs[f"{p}.{f}"][i]], dtype=getattr(base, f).dtype) for f in PLAYER_FIELDS}
            buttons = base.controller.buttons._replace(**{
                b: np.asarray([obs[f"{p}.button.{b}"][i]], bool) for b in "ABXYZLR"})
            controller = base.controller._replace(
                main_stick=base.controller.main_stick._replace(x=np.asarray([obs[f"{p}.main_x"][i]], np.float32),
                                                               y=np.asarray([obs[f"{p}.main_y"][i]], np.float32)),
                c_stick=base.controller.c_stick._replace(x=np.asarray([obs[f"{p}.c_x"][i]], np.float32),
                                                         y=np.asarray([obs[f"{p}.c_y"][i]], np.float32)),
                shoulder=np.asarray([obs[f"{p}.shoulder"][i]], np.float32),
                buttons=buttons)
            players[p] = base._replace(controller=controller, **fields)
        return self.template._replace(stage=np.asarray([obs["stage"][i]], np.uint8), **players)

    def step_one(self, obs, reset, i):
        agent = self.agents[i]
        output = agent.step(self.game(obs, i), np.asarray([reset[i]]))
        action = utils.map_single_structure(lambda x: x[0], output.controller_state)
        controller = agent.policy.controller_head.decode_controller(action)
        return (float(controller.main_stick.x), float(controller.main_stick.y), float(controller.c_stick.x),
                float(controller.c_stick.y), float(controller.shoulder),
                [bool(getattr(controller.buttons, b)) for b in ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")])

    def step(self, obs: dict, reset: np.ndarray, active: np.ndarray) -> dict:
        count = len(self.agents)
        main, c = np.full((count, 2), 0.5, np.float32), np.full((count, 2), 0.5, np.float32)
        shoulder, buttons = np.zeros(count, np.float32), np.zeros((count, 8), bool)
        indices = [i for i in range(count) if active[i]]
        for i, result in zip(indices, self.pool.map(lambda i: self.step_one(obs, reset, i), indices)):
            main[i], c[i], shoulder[i], buttons[i] = result[0:2], result[2:4], result[4], result[5]
        return {"main": main, "c": c, "shoulder": shoulder, "buttons": buttons}


def main() -> None:
    agents = None
    while (message := read()) is not None:
        if message["cmd"] == "init":
            agents = Agents(message["model"], message["count"], message.get("name"))
            write({"delay": agents.delay, "characters": agents.characters})
        elif message["cmd"] == "step":
            write(agents.step(message["obs"], message["reset"], message["active"]))


if __name__ == "__main__":
    main()
