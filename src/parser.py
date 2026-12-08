"""Parse py-slippi replay files into compact NumPy arrays."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import slippi


LEGAL_STAGES = {2, 8, 28, 31, 32}  # Fountain, Yoshi, Dream, BF, FD


def enum_value(value) -> int:
    """Return an enum's integer value without repr/printing bugs."""
    return int(getattr(value, "value", getattr(value, "_value_", value)))


def button_bits(buttons) -> np.ndarray:
    """Encode A, B, X, Y, Z, L, R as seven 0/1 values."""
    logical = enum_value(buttons.logical)
    names = ("A", "B", "X", "Y", "Z", "L", "R")
    # py-slippi exposes logical button flags with these Python enum names.
    return np.asarray([float(bool(logical & enum_value(getattr(buttons.Logical, name)))) for name in names], dtype=np.float32)


def parse_replay(path: str | Path) -> dict[str, np.ndarray] | None:
    """Parse an eligible 1v1 replay. Return None when filtered out."""
    path = Path(path)
    game = slippi.Game(path)

    # Slippi replays before 2.0 lack jumps, hitstun, and airborne, which every frame needs.
    if game.start.slippi is None or game.start.slippi.version.major < 2:
        return None

    stage = enum_value(game.start.stage)
    if game.start.is_teams or stage not in LEGAL_STAGES:
        return None

    occupied = [(port, player) for port, player in enumerate(game.start.players) if player]
    if len(occupied) != 2:
        return None
    if any(enum_value(player.type) != 0 for _, player in occupied):  # 0: human
        return None

    if game.end is None:
        return None
    method = enum_value(game.end.method)
    if method not in {1, 2, 3}:  # TIME, GAME, CONCLUSIVE
        return None
    if game.end.lras_initiator is not None:
        return None

    port_indexes = [port for port, _ in occupied]
    characters = np.asarray([enum_value(player.character) for _, player in occupied], dtype=np.int16)

    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    inputs: list[np.ndarray] = []

    for frame in game.frames:
        frame_states = []
        frame_actions = []
        frame_inputs = []
        for port_index in port_indexes:
            port = frame.ports[port_index]
            if port is None:
                frame_states.append(np.full(12, np.nan, dtype=np.float32))
                frame_actions.append(-1)
                frame_inputs.append(np.full(11, np.nan, dtype=np.float32))
                continue

            post = port.leader.post
            pre = port.leader.pre
            pos = post.position
            frame_states.append(np.asarray([
                pos.x, pos.y,
                np.nan, np.nan,  # velocity fields filled below
                post.damage, post.shield,
                float(post.direction),
                float(post.jumps) if post.jumps is not None else np.nan,
                float(post.hit_stun) if post.hit_stun is not None else np.nan,
                float(post.state_age) if post.state_age is not None else np.nan,
                float(post.stocks) if post.stocks is not None else np.nan,
                float(post.airborne) if post.airborne is not None else np.nan,
            ], dtype=np.float32))
            frame_actions.append(enum_value(post.state))

            joystick = pre.joystick
            cstick = pre.cstick
            stick_inputs = np.asarray([
                joystick.x, joystick.y, cstick.x, cstick.y,
                pre.triggers.logical,
            ], dtype=np.float32)
            frame_inputs.append(np.concatenate([stick_inputs, button_bits(pre.buttons)]))

        states.append(np.asarray(frame_states, dtype=np.float32))
        actions.append(np.asarray(frame_actions, dtype=np.int32))
        inputs.append(np.asarray(frame_inputs, dtype=np.float32))

    state = np.asarray(states, dtype=np.float32)  # [frame, player, fields]
    action = np.asarray(actions, dtype=np.int32)
    controller = np.asarray(inputs, dtype=np.float32)

    # State fields 2 and 3 are position change (velocity) between frames.
    velocity = np.diff(state[:, :, :2], axis=0)
    velocity = np.concatenate([np.zeros((1, 2, 2), dtype=np.float32), velocity], axis=0)
    state[:, :, 2:4] = velocity

    # Frames missing either player are not training samples.
    valid = np.all(np.isfinite(state), axis=(1, 2))
    state = state[valid]
    action = action[valid]
    controller = controller[valid]
    if state.shape[0] == 0:
        return None

    return {
        "character": characters,
        "stage": np.asarray([stage], dtype=np.int16),
        "state": state,
        "action": action,
        "input": controller,
        "frame_index": np.arange(state.shape[0], dtype=np.int32),
        "replay": np.asarray([path.name], dtype=np.str_),
    }


def save_replay(path: str | Path, output: str | Path) -> bool:
    parsed = parse_replay(path)
    if parsed is None:
        return False
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **parsed)
    return True


def parse_one(job: tuple[Path, Path]) -> str:
    """Parse one replay for a worker process. Returns 'eligible', 'filtered', or 'skipped'."""
    replay, marker = job
    try:
        return "eligible" if save_replay(replay, marker) else "filtered"
    except Exception as exc:  # A malformed replay must not stop the batch.
        print(f"SKIPPED malformed replay {replay}: {type(exc).__name__}: {exc}", flush=True)
        return "skipped"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Parallel parser processes")
    args = parser.parse_args()

    if not args.input.is_dir():
        output = args.output or Path("data/processed") / (args.input.stem + ".npz")
        print("Eligible:", save_replay(args.input, output))
        return

    output_dir = args.output or Path("data/processed/replays")
    done_list = output_dir / "_filtered.txt"  # replays already parsed and filtered out
    filtered_before = set(done_list.read_text().splitlines()) if done_list.exists() else set()
    replays: Iterable[Path] = sorted(
        replay
        for replay in args.input.rglob("*.slp")
        if not any(part.startswith(".") for part in replay.relative_to(args.input).parts)
    )
    jobs, existing = [], 0
    for replay in replays:
        marker = output_dir / replay.name.replace(".slp", ".npz")
        if marker.exists():
            existing += 1
        elif replay.name not in filtered_before:
            jobs.append((replay, marker))
    print(f"{existing} already parsed, {len(filtered_before)} already filtered, {len(jobs)} to parse", flush=True)

    counts = {"eligible": 0, "filtered": 0, "skipped": 0}
    output_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, done_list.open("a") as filtered_log:
        for index, ((replay, _), result) in enumerate(zip(jobs, pool.map(parse_one, jobs, chunksize=8)), start=1):
            counts[result] += 1
            if result != "eligible":
                filtered_log.write(replay.name + "\n")
            if index % 500 == 0:
                print(json.dumps({"parsed": index, "of": len(jobs), **counts}), flush=True)
    print(json.dumps({"done": len(jobs), **counts, "eligible_total": existing + counts["eligible"]}))


if __name__ == "__main__":
    main()
