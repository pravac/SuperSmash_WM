"""Training dashboard: a page at /dashboard (served by src.play) that summarises every run in runs/.

It reads only files the training scripts already write (args.json, metrics.jsonl, train.log, eval_*.json and the
pid files) and the GPU table from nvidia-smi, so it needs nothing from the runs themselves.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

from aiohttp import web

PAGE = Path(__file__).with_name("dashboard.html")
RUNS = Path("runs")
LOGS = Path("logs")
GPUS = (2, 3, 4, 5)
CURVE_POINTS = 240

_log_cache: dict[Path, tuple[int, dict]] = {}
_progress_history: dict[str, list[tuple[float, float]]] = {}


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return rows


def process(name: str) -> dict | None:
    """The run's training process, if it is still alive: pid and GPU."""
    for pid_file in (RUNS / name / "train.pid", LOGS / f"{name}.pid"):
        try:
            pid = int(pid_file.read_text().split()[0])
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (OSError, ValueError, IndexError):
            continue
        if "python" not in cmdline or name not in cmdline:
            continue
        gpu = None
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            gpu = next((item.split(b"=", 1)[1].decode() for item in environ
                        if item.startswith(b"CUDA_VISIBLE_DEVICES=")), None)
        except OSError:
            pass
        elapsed = None
        try:  # seconds since the process started: /proc/<pid>/stat field 22 is the start time in clock ticks
            start_ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
            uptime = float(Path("/proc/uptime").read_text().split()[0])
            elapsed = uptime - start_ticks / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            pass
        return {"pid": pid, "gpu": gpu, "elapsed": elapsed}
    return None


def parse_log(path: Path) -> dict:
    """Loss curve (downsampled) and position from a training log; cached until the file grows."""
    try:
        size = path.stat().st_size
    except OSError:
        return {}
    cached = _log_cache.get(path)
    if cached and cached[0] == size:
        return cached[1]
    points, per_epoch = [], {}
    with path.open() as handle:
        for line in handle:
            if not line.startswith('{"epoch"') and not line.startswith('{"iteration"') and not line.startswith('{"return"'):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "batch" in row:
                per_epoch[row["epoch"]] = max(per_epoch.get(row["epoch"], 0), row["batch"])
                points.append((row["epoch"], row["batch"], row["loss"]))
            elif "iteration" in row and "policy_loss" in row:
                points.append((0, row["iteration"], row["return"]))
    result = {"points": points, "per_epoch": per_epoch}
    _log_cache[path] = (size, result)
    return result


def progress(name: str, kind: str, args: dict, log: dict, running: bool, elapsed: float | None = None) -> dict:
    points = log.get("points", [])
    if not points:
        return {}
    if kind == "agent":
        total = int(args.get("iterations", 0) or 0)
        done = points[-1][1] + 1
        fraction = done / total if total else None
        label = f"update {done:,} / {total:,}"
        curve = [(p[1], p[2]) for p in points]
        curve_label = "dreamed return per training batch"
    else:
        epochs = int(args.get("epochs", 0) or 0)
        per_epoch = log["per_epoch"]
        epoch, batch = points[-1][0], points[-1][1]
        epoch_size = per_epoch.get(0) if epoch > 0 else None
        fraction = (epoch + min(1.0, batch / epoch_size)) / epochs if epoch_size and epochs else None
        label = f"epoch {epoch + 1} / {epochs}, batch {batch:,}" + (f" of ~{epoch_size:,}" if epoch_size else "")
        size = epoch_size or max(per_epoch.values())
        curve = [(e + b / size, loss) for e, b, loss in points]
        curve_label = "training loss (x = epochs)"
    step = max(1, len(curve) // CURVE_POINTS)
    smoothed = []
    for start in range(0, len(curve), step):  # mean of each chunk: readable trend, small payload
        chunk = curve[start:start + step]
        smoothed.append([round(chunk[-1][0], 4), round(sum(v for _, v in chunk) / len(chunk), 5)])
    eta = None
    if running and fraction is not None:
        now = time.time()
        history = _progress_history.setdefault(name, [])
        if not history or history[-1][1] != fraction:
            history.append((now, fraction))
        recent = [h for h in history if now - h[0] < 3600]
        if len(recent) >= 2 and recent[-1][1] > recent[0][1]:
            rate = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])
            eta = (1 - fraction) / rate
        elif elapsed and fraction and str(args.get("resume")) in ("None", ""):  # resumed runs would skew this
            eta = elapsed * (1 - fraction) / fraction  # average pace since the process started
    return {"fraction": fraction, "label": label, "curve": smoothed, "curve_label": curve_label, "eta_seconds": eta}


def world_model_results(directory: Path) -> dict:
    results = {}
    for key, file in (("original", "eval_best.json"), ("test_20k", "eval_best_20k.json")):
        data = read_json(directory / file)
        if not data or "model" not in data:
            continue
        model = data["model"]
        results[key] = {
            "position": [model["position_error"].get(h) for h in ("1", "10", "60")],
            "action_60": model.get("action_accuracy", {}).get("60"),
            "uplift_60": data.get("uplift", {}).get("vs_best_baseline", {}).get("60"),
            "fields_winning_60": sum(1 for v in data.get("field_uplift_vs_best_baseline", {}).get("60", {}).values()
                                     if v is not None and v > 0),
        }
    drift = read_json(directory / "eval_long.json")
    if drift and "seconds" in drift:
        results["drift"] = {second: row["median"] for second, row in drift["seconds"].items()}
    return results


def agent_results(directory: Path) -> dict:
    results = {"evals": [{"iteration": row["iteration"], "return": row["return"],
                          "stocks_lost": row.get("stocks_lost"), "stocks_taken": row.get("stocks_taken")}
                         for row in read_jsonl(directory / "metrics.jsonl") if "iteration" in row and "return" in row]}
    baseline = read_json(directory / "baseline.json")
    if baseline:
        results["baseline_return"] = baseline.get("return")
    replay = read_json(directory / "eval_agent.json")
    if replay:
        results["replay_test"] = {key: replay[key] for key in ("human", "bc", "rl", "human_real") if key in replay}
        results["dream_vs_real"] = replay.get("dream_vs_real_correlation", {}).get("return")
    return results


def gpu_table() -> list[dict]:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    table = []
    for line in output.strip().splitlines():
        index, utilization, used, total = (part.strip() for part in line.split(","))
        if int(index) in GPUS:
            table.append({"index": int(index), "utilization": int(utilization),
                          "memory_used": int(used), "memory_total": int(total)})
    return table


def collect() -> dict:
    runs = []
    for directory in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if not directory.is_dir():
            continue
        name = directory.name
        kind = "agent" if name.startswith("agent") else "policy" if name.startswith("policy") else "world model"
        args = read_json(directory / "args.json") or {}
        alive = process(name)
        log_path = LOGS / f"{name}.log" if kind == "agent" else directory / "train.log"
        entry = {"name": name, "kind": kind, "running": alive is not None, "gpu": alive and alive["gpu"]}
        try:
            entry["updated"] = max(path.stat().st_mtime for path in directory.iterdir())
        except ValueError:
            entry["updated"] = directory.stat().st_mtime
        if alive:
            entry["progress"] = progress(name, kind, args, parse_log(log_path), True, alive["elapsed"])
        if kind == "world model":
            entry["results"] = world_model_results(directory)
            entry["epochs"] = [{"epoch": row["epoch"], "train_loss": row.get("train_loss"), "val_loss": row.get("val_loss")}
                               for row in read_jsonl(directory / "metrics.jsonl") if "epoch" in row]
        elif kind == "agent":
            entry["results"] = agent_results(directory)
            entry["config"] = {key: args.get(key) for key in ("world_model", "iterations", "stock_value")}
        runs.append(entry)
    game = None
    try:
        pid = int((LOGS / "play.pid").read_text().split()[0])
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        flags = [part.decode() for part in cmdline]
        game = {flag.lstrip("-"): flags[i + 1] for i, flag in enumerate(flags[:-1])
                if flag in ("--world-model", "--watch-world-model", "--agent", "--policy")}
    except (OSError, ValueError, IndexError):
        pass
    return {"time": time.time(), "runs": runs, "gpus": gpu_table(), "game": game}


def add_routes(app: web.Application) -> None:
    async def page(_request):
        return web.FileResponse(PAGE)

    async def api(_request):
        loop = asyncio.get_running_loop()  # file reads and nvidia-smi off the game's event loop
        return web.json_response(await loop.run_in_executor(None, collect))

    app.router.add_get("/dashboard", page)
    app.router.add_get("/api/runs", api)
