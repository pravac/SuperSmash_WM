"""Build the paper's tables (paper/tables/*.tex) and figures (paper/figures/*.pdf) from run outputs.

    .venv/bin/python paper/make_assets.py

Every number in the paper comes from here. Inputs (all produced by the scripts in src/):
- runs/<run>/paper_eval_20k.json, paper_eval.json  (src.eval, per-replay values)
- runs/<run>/paper_long.json                       (src.eval_long, per-clip values)
- runs/<agent>/paper_agent_h60.json, _h180.json     (src.eval_agent, per-episode values)
- runs/llm_world/nemotron.json, runs/llm_player/nemotron.json
Missing inputs are skipped (rows show "--"), so the script can run while experiments finish.
Intervals are 95% bootstrap CIs (src/stats.py): over test replays (or clips / episodes), and over
training seeds where a configuration has several.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stats import bootstrap, paired  # noqa: E402

RUNS = ROOT / "runs"
TABLES = ROOT / "paper" / "tables"
FIGURES = ROOT / "paper" / "figures"
HORIZONS = ("1", "10", "60")
FIELDS = ("x", "y", "velocity_x", "velocity_y", "percent", "shield", "facing",
          "jumps_left", "hitstun", "action_frame", "stocks", "airborne")
# Categorical palette (fixed order) for figures.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8a5cf6", "#6b6b6b"]

# Main full-data models (68K replays), one seed each.
FULL = [
    ("GRU, 1-s windows", "gru_full_kin_roll60_mask_stable"),
    ("GRU, 1-s, one-step weight 3", "gru_full_kin_roll60_mask_stable_tw3"),
    ("GRU, 1-s, weight 3, input $t{+}1$", "gru_full_kin_roll60_mask_stable_tw3_next"),
    ("Transformer, 1-s, input $t{+}1$", "tf_full_kin_roll60_mask_stable_next"),
    ("GRU, 1-s $\\rightarrow$ 5-s fine-tune (ours)", "gru_full_kin_seq300_roll240_mask_stable_tw3_ft"),
    ("GRU, hidden 512, 1-s windows", "gru512_full_kin_roll60_mask_stable"),
    ("GRU, hidden 512, 1-s $\\rightarrow$ 5-s fine-tune", "gru512_full_kin_seq300_roll240_mask_stable_tw3_ft"),
]
# 14K-replay configurations, three seeds each (seed 7 runs predate runs/paper/).
SEEDED = [
    ("GRU, teacher forcing only", "gru_tf0", {}),
    ("GRU, 1-s rollouts", "gru_roll60", {7: "gru20k_kin_roll60_mask_stable", 8: "gru20k_kin_roll60_mask_stable_seed8"}),
    ("GRU, hidden 512, 1-s rollouts", "gru512_roll60", {}),
    ("GRU, hidden 1024, 1-s rollouts, lr $3{\\times}10^{-4}$", "gru1024_lr3e4_roll60", {}),
    ("GRU, 1-s, weight 3, input $t{+}1$", "gru_roll60_tw3_next", {7: "gru20k_kin_roll60_mask_stable_tw3_next"}),
    ("GRU, 5-s rollouts, weight 3, input $t{+}1$", "gru_roll240_tw3_next", {7: "gru20k_kin_seq300_roll240_mask_stable_tw3_next"}),
    ("Transformer, 1-s rollouts", "tf_roll60", {7: "tf20k_kin_roll60_mask_stable"}),
    ("MLP (4-frame window), 1-s rollouts", "mlp_roll60", {}),
    ("RSSM (DreamerV3-style), teacher forcing", "rssm_tf0", {}),
    ("RSSM (DreamerV3-style), 1-s rollouts", "rssm_roll60", {}),
]
SCALING = [("688", "gru_kin_roll60_mask_stable"), ("14K", "gru20k_kin_roll60_mask_stable"),
           ("68K", "gru_full_kin_roll60_mask_stable")]


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def seed_dirs(key: str, existing: dict) -> list[Path]:
    dirs = [RUNS / name for name in existing.values()]
    for seed in (7, 8, 9):
        if seed not in existing:
            dirs.append(RUNS / "paper" / f"{key}_s{seed}")
    return dirs


def per_replay(evals: list[dict], kind: str, name: str, h: str) -> np.ndarray | None:
    rows = [e["per_replay"][kind][name][h] for e in evals if e and "per_replay" in e]
    if not rows:
        return None
    width = min(len(r) for r in rows)
    return np.array([r[:width] for r in rows])


def ci(result: dict | None, digits: int = 2, bold: bool = False, pct: bool = False) -> str:
    if result is None:
        return "--"
    scale = 100.0 if pct else 1.0
    mean = f"{result['mean'] * scale:.{digits}f}"
    if bold:
        mean = f"\\textbf{{{mean}}}"
    return f"{mean}\\,{{\\scriptsize[{result['low'] * scale:.{digits}f}, {result['high'] * scale:.{digits}f}]}}"


def write(name: str, text: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(text)
    print(f"wrote tables/{name}")


def best_baseline_name(evals: list[dict], h: str) -> str:
    e = evals[0]
    return min(("copy_last", "constant_velocity"), key=lambda b: e[b]["position_error"][h])


def fields_winning(evals: list[dict], h: str = "60") -> str:
    counts = []
    for e in evals:
        values = (e.get("field_uplift_vs_best_baseline") or {}).get(h) or {}
        counts.append(sum(1 for v in values.values() if v is not None and v > 0))
    return f"{np.mean(counts):.0f}" if len(set(counts)) == 1 else f"{min(counts)}--{max(counts)}"


def drift_rows(longs: list[dict], second: str, key: str = "model") -> np.ndarray | None:
    rows = [l["per_clip"][second][key] for l in longs if l and "per_clip" in l]
    if not rows:
        return None
    width = min(len(r) for r in rows)
    return np.array([r[:width] for r in rows])


def median_ci(values: np.ndarray | None) -> dict | None:
    """Median over clips (pooled over seeds) with a bootstrap CI over clips."""
    if values is None:
        return None
    rng = np.random.default_rng(0)
    pooled = values.mean(axis=0)  # mean over seeds per clip
    draws = [np.median(pooled[rng.integers(0, len(pooled), len(pooled))]) for _ in range(4000)]
    return {"mean": float(np.median(pooled)), "low": float(np.percentile(draws, 2.5)),
            "high": float(np.percentile(draws, 97.5))}


# ---------------------------------------------------------------------------------------------
def table_main() -> dict:
    """Full-data models on the 1,477-replay test set, with baselines."""
    rows, evals_by = [], {}
    for label, run in FULL:
        e = load(RUNS / run / "paper_eval_20k.json")
        if e:
            evals_by[label] = e
    if not evals_by:
        return {}
    any_eval = next(iter(evals_by.values()))
    header = ("\\begin{tabular}{lccccccc}\n\\toprule\n"
              "Model & \\multicolumn{3}{c}{Position error (units) at frame $\\downarrow$} & Uplift at 60 $\\uparrow$ & Action acc. $\\uparrow$ & Fields & Median gap $\\downarrow$ \\\\\n"
              "\\cmidrule(lr){2-4}\n & 1 & 10 & 60 & vs.\\ best baseline & at 60 & beating & at 10\\,s \\\\\n\\midrule\n")
    for name, label in (("copy_last", "Copy last frame"), ("constant_velocity", "Constant velocity")):
        cells = [ci(bootstrap(per_replay([any_eval], "position_error", name, h))) for h in HORIZONS]
        acc = ci(bootstrap(per_replay([any_eval], "action_accuracy", name, "60")), 3) if name == "copy_last" else "--"
        rows.append(f"{label} & " + " & ".join(cells) + f" & -- & {acc} & -- & -- \\\\")
    rows.append("\\midrule")
    best60 = min(evals_by.values(), key=lambda e: e["model"]["position_error"]["60"])
    for label, e in evals_by.items():
        cells = []
        for h in HORIZONS:
            values = per_replay([e], "position_error", "model", h)
            best = min(x["model"]["position_error"][h] for x in evals_by.values())
            cells.append(ci(bootstrap(values), bold=abs(e["model"]["position_error"][h] - best) < 1e-9))
        base = best_baseline_name([e], "60")
        up = paired(per_replay([e], "position_error", base, "60"), per_replay([e], "position_error", "model", "60"))
        uplift = f"+{up['uplift']:.0f}\\%\\,{{\\scriptsize[{up['uplift_low']:.0f}, {up['uplift_high']:.0f}]}}"
        acc = ci(bootstrap(per_replay([e], "action_accuracy", "model", "60")), 3)
        run = dict(FULL)[label]
        long = load(RUNS / run / "paper_long.json")
        gap = ci(median_ci(drift_rows([long], "9.8")), 1) if long else "--"
        rows.append(f"{label} & " + " & ".join(cells) + f" & {uplift} & {acc} & {fields_winning([e])}/12 & {gap} \\\\")
    body = "\n".join(rows)
    write("main.tex", header + body + "\n\\bottomrule\n\\end{tabular}\n")
    return evals_by


def table_seeds() -> dict:
    """14K-replay ablation: mean over seeds, CI over seeds and test replays."""
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Configuration (14K replays) & Seeds & \\multicolumn{3}{c}{Position error at frame $\\downarrow$} & Action acc. $\\uparrow$ & Median gap $\\downarrow$ \\\\",
             "\\cmidrule(lr){3-5}", " & & 1 & 10 & 60 & at 60 & at 10\\,s \\\\", "\\midrule"]
    results = {}
    for label, key, existing in SEEDED:
        evals = [load(d / "paper_eval_20k.json") for d in seed_dirs(key, existing)]
        evals = [e for e in evals if e]
        longs = [load(d / "paper_long.json") for d in seed_dirs(key, existing)]
        longs = [l for l in longs if l]
        if not evals:
            lines.append(f"{label} & 0 & -- & -- & -- & -- & -- \\\\")
            continue
        cells = [bootstrap(per_replay(evals, "position_error", "model", h)) for h in HORIZONS]
        results[label] = {"evals": evals, "longs": longs, "position": cells}
        acc = bootstrap(per_replay(evals, "action_accuracy", "model", "60"))
        gap = median_ci(drift_rows(longs, "9.8")) if longs else None
        lines.append(f"{label} & {len(evals)} & " + " & ".join(ci(c) for c in cells) +
                     f" & {ci(acc, 3)} & {ci(gap, 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("seeds.tex", "\n".join(lines) + "\n")
    return results


def table_scaling() -> None:
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Training replays & \\multicolumn{3}{c}{Position error at frame (78-replay test set) $\\downarrow$} & Action acc. at 60 $\\uparrow$ \\\\",
             "\\cmidrule(lr){2-4}", " & 1 & 10 & 60 & \\\\", "\\midrule"]
    for label, run in SCALING:
        e = load(RUNS / run / "paper_eval.json")
        if not e:
            lines.append(f"{label} & -- & -- & -- & -- \\\\")
            continue
        cells = [ci(bootstrap(per_replay([e], "position_error", "model", h))) for h in HORIZONS]
        acc = ci(bootstrap(per_replay([e], "action_accuracy", "model", "60")), 3)
        lines.append(f"{label} & " + " & ".join(cells) + f" & {acc} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("scaling.tex", "\n".join(lines) + "\n")


def table_fields(run: str) -> None:
    e = load(RUNS / run / "paper_eval_20k.json")
    if not e:
        return
    names = {"velocity_x": "velocity $x$", "velocity_y": "velocity $y$", "jumps_left": "jumps left",
             "action_frame": "action frame", "x": "$x$", "y": "$y$"}
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Field & \\multicolumn{2}{c}{1 frame} & \\multicolumn{2}{c}{10 frames} & \\multicolumn{2}{c}{60 frames} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
             " & MAE & vs.\\ best & MAE & vs.\\ best & MAE & vs.\\ best \\\\", "\\midrule"]
    for field in FIELDS:
        cells = []
        for h in HORIZONS:
            mae = e["model"]["field_mae"][h][field]
            up = e["field_uplift_vs_best_baseline"][h][field]
            cells += [f"{mae:.3g}", "--" if up is None else f"{up:+.0f}\\%"]
        lines.append(f"{names.get(field, field)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("fields.tex", "\n".join(lines) + "\n")


def table_events(run: str) -> None:
    e = load(RUNS / run / "paper_eval_20k.json")
    if not e:
        return
    events = ("hit", "landing", "ledge_grab", "respawn", "none")
    lines = ["\\begin{tabular}{l" + "c" * len(events) + "}", "\\toprule",
             "Horizon & " + " & ".join(x.replace("_", " ") for x in events) + " \\\\", "\\midrule"]
    for h in ("10", "60"):
        cells = []
        for event in events:
            row = e["events"][event][h]
            up = row["uplift_vs_best_baseline"]
            cells.append(f"{row['model']:.1f} ({'--' if up is None else f'{up:+.0f}\\%'}, $n$={row['rollouts']})")
        lines.append(f"{h} frames & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("events.tex", "\n".join(lines) + "\n")


def table_llm_world() -> dict | None:
    data = load(RUNS / "llm_world" / "nemotron.json")
    if not data:
        return None
    order = [("copy_last", "Copy last frame"), ("constant_velocity", "Constant velocity"),
             ("llm_nothink-0", "Nemotron 3.5 Super, no reasoning, zero-shot"),
             ("llm_nothink-3", "Nemotron 3.5 Super, no reasoning, 3 examples"),
             ("llm_think-0", "Nemotron 3.5 Super, reasoning, zero-shot"),
             ("tf_full_kin_roll60_mask_stable_next", "Transformer world model (ours)"),
             ("gru_full_kin_roll60_mask_stable", "GRU world model, 1-s windows (ours)"),
             ("gru_full_kin_seq300_roll240_mask_stable_tw3_ft@30f", "GRU world model, fine-tuned, 30-frame context"),
             ("gru_full_kin_seq300_roll240_mask_stable_tw3_ft", "GRU world model, fine-tuned (ours)")]
    lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
             "Predictor & Parsed & \\multicolumn{3}{c}{Position error at frame $\\downarrow$} & Damage error $\\downarrow$ & \\multicolumn{2}{c}{Action acc. $\\uparrow$} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}", " & & 1 & 10 & 60 & at 60 & at 10 & at 60 \\\\", "\\midrule"]
    for key, label in order:
        m = data["methods"].get(key)
        if not m:
            continue
        if key == "llm_nothink-0" or key == "tf_full_kin_roll60_mask_stable_next":
            lines.append("\\midrule")
        parse = f"{100 * m['parse_rate']:.0f}\\%" if key.startswith("llm") else "--"
        lines.append(f"{label} & {parse} & " + " & ".join(ci(m[f'position_{h}'], 1) for h in HORIZONS) +
                     f" & {ci(m['percent_60'], 1)} & " + ("-- & --" if key == "constant_velocity" else f"{ci(m['action_10'], 2)} & {ci(m['action_60'], 2)}") + " \\\\")
    # Reasoning often runs out of tokens; also score every predictor on only the rollouts it answered.
    responses = ROOT / "runs" / "llm_world" / "nemotron.responses.jsonl"
    rows = [json.loads(line) for line in responses.read_text().splitlines()] if responses.exists() else []
    answered = {(Path(r["replay"]).stem, int(r["start"])) for r in rows if r["method"] == "llm_think-0" and r["parsed"]}
    if answered:
        mask = np.array([(stem, int(start)) in answered for stem, start in data["rollout_ids"]])
        pr = data["per_rollout"]
        sub = lambda name, h, metric="position": np.array(pr[f"{name}|{h}|{metric}"])[mask]
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{Only the {mask.sum()} rollouts the reasoning model answered:}}}} \\\\")
        for key, label in (("copy_last", "Copy last frame"), ("llm_think-0", "Nemotron 3.5 Super, reasoning"),
                           ("gru_full_kin_seq300_roll240_mask_stable_tw3_ft", "GRU world model, fine-tuned (ours)")):
            lines.append(f"{label} & -- & " + " & ".join(ci(bootstrap(sub(key, h)), 1) for h in HORIZONS) +
                         f" & {ci(bootstrap(sub(key, '60', 'percent')), 1)} & {ci(bootstrap(sub(key, '10', 'action')), 2)}"
                         f" & {ci(bootstrap(sub(key, '60', 'action')), 2)} \\\\")
        think = [r for r in rows if r["method"] == "llm_think-0"]
        data["think_answered"] = int(mask.sum())
        data["think_cutoff"] = sum(r.get("finish_reason") == "length" for r in think)
        data["think_minutes"] = float(np.median([r["seconds"] for r in think]) / 60)
        data["vs_think"] = paired(sub("llm_think-0", "60")[None], sub("gru_full_kin_seq300_roll240_mask_stable_tw3_ft", "60")[None])
        data["think_vs_copy"] = paired(sub("copy_last", "60")[None], sub("llm_think-0", "60")[None])
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("llm_world.tex", "\n".join(lines) + "\n")
    return data


def table_llm_sft() -> dict:
    """Small open LLMs, zero-shot and LoRA fine-tuned, on the same 200 rollouts as table_llm_world."""
    reference = load(RUNS / "llm_world" / "nemotron.json")
    if not reference:
        return {}
    models = [("Qwen3.5-9B", "qwen35_9b"), ("Nemotron 3.5 Lightning 30B-A3B", "nemotron35_lightning")]
    gru = "gru_full_kin_seq300_roll240_mask_stable_tw3_ft"
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Predictor & Parsed & \\multicolumn{3}{c}{Position error at frame $\\downarrow$} & Action acc. $\\uparrow$ & GRU uplift \\\\",
             "\\cmidrule(lr){3-5}", " & & 1 & 10 & 60 & at 60 & at 60 \\\\", "\\midrule"]
    m = reference["methods"]
    for key, label in (("copy_last", "Copy last frame"), ("llm_nothink-0", "Nemotron 3.5 Super 120B, zero-shot")):
        parse = "--" if key == "copy_last" else f"{100 * m[key]['parse_rate']:.0f}\\%"
        lines.append(f"{label} & {parse} & " +
                     " & ".join(ci(m[key][f"position_{h}"], 1) for h in HORIZONS) + f" & {ci(m[key]['action_60'], 2)} & -- \\\\")
    out = {}
    for label, run in models:
        for kind, suffix in (("zero_shot", "zero-shot"), ("sft", "LoRA fine-tuned")):
            data = load(RUNS / "llm_sft" / run / f"eval_{kind}.json")
            if not data:
                lines.append(f"{label}, {suffix} & \\multicolumn{{6}}{{c}}{{\\tbd{{pending}}}} \\\\")
                continue
            name, r = next(iter(data["methods"].items()))
            up = r["paired_vs_world_model"]["position_60"]
            out[(run, kind)] = r
            lines.append(f"{label}, {suffix} & {100 * r['parse_rate']:.0f}\\% & " +
                         " & ".join(ci(r[f"position_{h}"], 1) for h in HORIZONS) +
                         f" & {ci(r['action_60'], 2)} & +{up['uplift']:.0f}\\%\\,{{\\scriptsize[{up['uplift_low']:.0f}, {up['uplift_high']:.0f}]}} \\\\")
    big = load(RUNS / "llm_sft" / "qwen35_9b_16k" / "eval_sft.json")
    if big:  # same recipe on four times the examples
        name, r = next(iter(big["methods"].items()))
        up = r["paired_vs_world_model"]["position_60"]
        out[("qwen35_9b_16k", "sft")] = r
        lines.append(f"Qwen3.5-9B, LoRA fine-tuned, 16K examples & {100 * r['parse_rate']:.0f}\\% & " +
                     " & ".join(ci(r[f"position_{h}"], 1) for h in HORIZONS) +
                     f" & {ci(r['action_60'], 2)} & +{up['uplift']:.0f}\\%\\,{{\\scriptsize[{up['uplift_low']:.0f}, {up['uplift_high']:.0f}]}} \\\\")
    lines.append("\\midrule")
    lines.append("GRU world model, fine-tuned (ours) & -- & " + " & ".join(ci(m[gru][f"position_{h}"], 1) for h in HORIZONS) +
                 f" & {ci(m[gru]['action_60'], 2)} & -- \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("llm_sft.tex", "\n".join(lines) + "\n")
    return out


def table_agents() -> dict:
    """Replay-opponent test in the fine-tuned world model; RL configurations pooled over seeds."""
    configs = {"60": [("RL, 1-s dreams", ["agent_v6_gru_full_ft_4k", "paper/agent_h60_s8", "paper/agent_h60_s9"]),
                      ("RL, 3-s dreams", ["agent_v7_gru_full_ft_h180", "paper/agent_h180_s8", "paper/agent_h180_s9"])]}
    configs["180"] = configs["60"]
    out = {}
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             "Episode & Our side & Seeds & Return $\\uparrow$ & Damage dealt $\\uparrow$ & Damage taken $\\downarrow$ & Stocks taken $\\uparrow$ & Stocks lost $\\downarrow$ \\\\",
             "\\midrule"]
    for h in ("60", "180"):
        reference = None
        rows = []
        for label, dirs in configs[h]:
            results = [load(RUNS / d / f"paper_agent_h{h}.json") for d in dirs]
            results = [r for r in results if r and "per_episode" in r]
            if not results:
                continue
            reference = reference or results[0]
            rows.append((label, results))
        if reference is None:
            continue
        seconds = int(h) // 60
        def cells(tables, key):
            width = min(len(t[key]) for t in tables)
            return np.array([t[key][:width] for t in tables])
        fixed = [("Real player's inputs (dream)", "human"), ("Behavior cloning", "bc")]
        for label, name in fixed:
            t = [reference["per_episode"][name]]
            lines.append(f"{seconds}\\,s & {label} & -- & " + " & ".join(
                ci(bootstrap(cells(t, k)), 3 if k in ("return", "stocks_taken", "stocks_lost") else 2)
                for k in ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")) + " \\\\")
        for label, results in rows:
            t = [r["per_episode"]["rl"] for r in results]
            lines.append(f"{seconds}\\,s & {label} & {len(t)} & " + " & ".join(
                ci(bootstrap(cells(t, k)), 3 if k in ("return", "stocks_taken", "stocks_lost") else 2)
                for k in ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")) + " \\\\")
            out[(h, label)] = results
        real = reference.get("human_real", {})
        lines.append(f"{seconds}\\,s & What really happened & -- & 0 & {real.get('damage_dealt', 0):.2f} & "
                     f"{real.get('damage_taken', 0):.2f} & {real.get('stocks_taken', 0):.3f} & {real.get('stocks_taken', 0):.3f} \\\\")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\footnotesize Dream vs.\\ real return correlation (real player's inputs): "
                     f"{reference['dream_vs_real_correlation']['return']:.2f}; episodes per row: {reference['episodes']}.}} \\\\")
        if h == "60":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("agents.tex", "\n".join(lines) + "\n")
    return out


def table_llm_player() -> dict | None:
    data = load(RUNS / "llm_player" / "nemotron.json")
    if not data:
        return None
    labels = {"human": "Real player's inputs (dream)", "bc": "Behavior cloning", "random_moves": "Random moves (menu, every 10 frames)",
              "llm_nothink": "Nemotron 3.5 Super, no reasoning", "llm_think": "Nemotron 3.5 Super, reasoning"}
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Our side & Episodes & Return $\\uparrow$ & Damage dealt $\\uparrow$ & Damage taken $\\downarrow$ & Stocks taken $\\uparrow$ & Stocks lost $\\downarrow$ \\\\", "\\midrule"]
    for name, m in data["methods"].items():
        label = labels.get(name) or ("RL, " + ("3-s dreams" if "h180" in name else "1-s dreams"))
        lines.append(f"{label} & {m['episodes']} & " + " & ".join(
            ci(m[k], 3 if k in ("return", "stocks_taken", "stocks_lost") else 2)
            for k in ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")) + " \\\\")
    think = load(RUNS / "llm_player" / "nemotron_think.json")
    if think:  # separate, smaller run: its own baselines on the same 64 episodes
        lines.append("\\midrule")
        for name, label in (("bc", "Behavior cloning (64-episode subset)"), ("random_moves", "Random moves (64-episode subset)"),
                            ("llm_think", "Nemotron 3.5 Super, reasoning")):
            m = think["methods"][name]
            lines.append(f"{label} & {m.get('episodes', think['episodes'])} & " + " & ".join(
                ci(m[k], 3 if k in ("return", "stocks_taken", "stocks_lost") else 2)
                for k in ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("llm_player.tex", "\n".join(lines) + "\n")
    return data


# ---------------------------------------------------------------------------------------------
def below_legend(fig, ax) -> None:
    """Legend under the axes, with fixed margins and no tight cropping, so figures placed
    side by side come out the same size with their axes level."""
    fig.subplots_adjust(left=0.16, right=0.975, top=0.975, bottom=0.34)
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=2, columnspacing=1.0, handlelength=1.8)


def figures(main_evals: dict, seeds: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#6b6b6b", "legend.frameon": False, "lines.linewidth": 1.6,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Error vs horizon.
    if main_evals:
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        any_eval = next(iter(main_evals.values()))
        steps = np.arange(1, 61)
        for i, (name, label) in enumerate((("copy_last", "Copy last frame"), ("constant_velocity", "Constant velocity"))):
            ax.plot(steps, any_eval["position_error_curve"][name], color="#6b6b6b", linestyle=("--", ":")[i], label=label)
        keep = ["GRU, 1-s windows", "Transformer, 1-s, input $t{+}1$", "GRU, 1-s $\\rightarrow$ 5-s fine-tune (ours)"]
        for i, label in enumerate(k for k in keep if k in main_evals):
            ax.plot(steps, main_evals[label]["position_error_curve"]["model"], color=PALETTE[i], label=label.replace(" (ours)", ""))
        ax.set_xlabel("Frames predicted open loop")
        ax.set_ylabel("Position error (units)")
        ax.set_ylim(0, 45)
        below_legend(fig, ax)
        fig.savefig(FIGURES / "error_vs_horizon.pdf", bbox_inches=fig.bbox_inches)  # exact figure size, not the tight crop
        plt.close(fig)
        print("wrote figures/error_vs_horizon.pdf")

    # 2. Long-horizon drift with CI bands, plus model-free guesses.
    runs = [("GRU, 1-s windows (68K)", "gru_full_kin_roll60_mask_stable"),
            ("GRU, 5-s windows (14K)", "gru20k_kin_seq300_roll240_mask_stable_tw3_next"),
            ("GRU, fine-tuned (68K, ours)", "gru_full_kin_seq300_roll240_mask_stable_tw3_ft")]
    longs = [(label, load(RUNS / run / "paper_long.json")) for label, run in runs]
    longs = [(label, l) for label, l in longs if l]
    if longs:
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        seconds = sorted(longs[0][1]["per_clip"], key=float)
        xs = [float(s) for s in seconds]
        for i, (label, l) in enumerate(longs):
            stats = [median_ci(np.array([l["per_clip"][s]["model"]])) for s in seconds]
            ax.plot(xs, [s["mean"] for s in stats], color=PALETTE[i], marker="o", markersize=3, label=label)
            ax.fill_between(xs, [s["low"] for s in stats], [s["high"] for s in stats], color=PALETTE[i], alpha=0.15, lw=0)
        l = longs[0][1]
        for key, label, style in (("stay", "Guess: stays where it started", "--"), ("centre", "Guess: stage centre", ":")):
            ax.plot(xs, [np.median(l["per_clip"][s][key]) for s in seconds], color="#6b6b6b", linestyle=style, label=label)
        ax.set_xlabel("Seconds dreamed")
        ax.set_ylabel("Median dream-to-real gap (units)")
        below_legend(fig, ax)
        fig.savefig(FIGURES / "drift.pdf", bbox_inches=fig.bbox_inches)  # exact figure size, not the tight crop
        plt.close(fig)
        print("wrote figures/drift.pdf")

    # 3. Seed ablation: 60-frame error by configuration, with CI.
    if seeds:
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        labels = list(seeds)
        values = [seeds[k]["position"][2] for k in labels]
        y = np.arange(len(labels))[::-1]
        ax.errorbar([v["mean"] for v in values], y,
                    xerr=[[v["mean"] - v["low"] for v in values], [v["high"] - v["mean"] for v in values]],
                    fmt="o", color=PALETTE[0], markersize=4, capsize=2, lw=1.2)
        for yi, k in zip(y, labels):
            seeds_n = len(seeds[k]["evals"])
            ax.annotate(f"n={seeds_n}", (values[labels.index(k)]["high"], yi), xytext=(4, -2),
                        textcoords="offset points", fontsize=6, color="#6b6b6b")
        ax.set_yticks(y)
        ax.set_yticklabels([l.replace("$t{+}1$", "t+1") for l in labels], fontsize=6.5)
        ax.set_xlabel("Position error at 60 frames (units)")
        ax.grid(axis="y", visible=False)
        fig.savefig(FIGURES / "seeds.pdf")
        plt.close(fig)
        print("wrote figures/seeds.pdf")

    # 4. RL learning curves (return vs the behavior-cloned opponent during training), mean and range over seeds.
    groups = {"RL, 1-s dreams": ["agent_v6_gru_full_ft_4k", "paper/agent_h60_s8", "paper/agent_h60_s9"],
              "RL, 3-s dreams": ["agent_v7_gru_full_ft_h180", "paper/agent_h180_s8", "paper/agent_h180_s9"]}
    curves = {}
    for label, dirs in groups.items():
        runs_curves = []
        for d in dirs:
            path = RUNS / d / "metrics.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows = [r for r in rows if "iteration" in r and "return" in r]
            baseline = load(RUNS / d / "baseline.json")
            if rows and baseline:
                runs_curves.append(([0] + [r["iteration"] + 1 for r in rows], [baseline["return"]] + [r["return"] for r in rows]))
        if runs_curves:
            curves[label] = runs_curves
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2))
        for ax, (label, runs_curves) in zip(axes, curves.items()):
            width = min(len(c[0]) for c in runs_curves)
            xs = np.array(runs_curves[0][0][:width])
            ys = np.array([c[1][:width] for c in runs_curves])
            ax.plot(xs, ys.mean(0), color=PALETTE[0], label=f"mean of {len(runs_curves)} seed(s)")
            if len(runs_curves) > 1:
                ax.fill_between(xs, ys.min(0), ys.max(0), color=PALETTE[0], alpha=0.2, lw=0, label="range")
            ax.axhline(0, color="#6b6b6b", lw=0.8)
            ax.set_title(label + (" (60-frame episodes)" if "1-s" in label else " (180-frame episodes)"), fontsize=8)
            ax.set_xlabel("Actor-critic updates")
            ax.set_ylabel("Return vs. BC opponent")
            ax.legend(fontsize=6)
        fig.savefig(FIGURES / "rl_curves.pdf")
        plt.close(fig)
        print("wrote figures/rl_curves.pdf")


def numbers(main_evals, seeds, llm, agents, player) -> None:
    """Key numbers quoted in the text, as LaTeX macros (tables/numbers.tex)."""
    macros = {}
    def put(name, value):
        macros[name] = value
    best = "GRU, 1-s $\\rightarrow$ 5-s fine-tune (ours)"
    if best in main_evals:
        e = main_evals[best]
        for h, word in zip(HORIZONS, ("One", "Ten", "Sixty")):
            put(f"best{word}", f"{e['model']['position_error'][h]:.2f}")
        base = best_baseline_name([e], "60")
        up = paired(per_replay([e], "position_error", base, "60"), per_replay([e], "position_error", "model", "60"))
        put("bestUpliftSixty", f"{up['uplift']:.0f}")
        put("bestActionSixty", f"{e['model']['action_accuracy']['60']:.3f}")
        put("copySixty", f"{e['copy_last']['position_error']['60']:.2f}")
        put("actionRatioSixty", f"{e['model']['action_accuracy']['60'] / e['copy_last']['action_accuracy']['60']:.0f}")
        put("testReplays", f"{e['replays']:,}".replace(",", "{,}"))
        put("testRollouts", f"{e['rollouts']:,}".replace(",", "{,}"))
    if llm and "methods" in llm:
        m = llm["methods"]; gru = "gru_full_kin_seq300_roll240_mask_stable_tw3_ft"
        p = llm.get("paired_vs_first_world_model", {}).get("llm_nothink-0", {}).get("position_60")
        put("llmNoThinkSixty", f"{m['llm_nothink-0']['position_60']['mean']:.1f}")
        put("llmNoThinkTen", f"{m['llm_nothink-0']['position_10']['mean']:.1f}")
        put("llmGruSixty", f"{m[gru]['position_60']['mean']:.1f}")
        put("llmGruTen", f"{m[gru]['position_10']['mean']:.1f}")
        put("llmCopySixty", f"{m['copy_last']['position_60']['mean']:.1f}")
        put("llmVelTen", f"{m['constant_velocity']['position_10']['mean']:.1f}")
        if "vs_think" in llm:
            v, c = llm["vs_think"], llm["think_vs_copy"]
            put("thinkAnswered", str(llm["think_answered"])); put("thinkCutoff", str(llm["think_cutoff"]))
            put("thinkMinutes", f"{llm['think_minutes']:.0f}")
            put("gruOverThink", f"{v['uplift']:.0f}"); put("gruOverThinkLow", f"{v['uplift_low']:.0f}")
            put("gruOverThinkHigh", f"{v['uplift_high']:.0f}")
            put("thinkVsCopy", f"{-c['uplift']:.0f}")
    text = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
    write("numbers.tex", text + "\n")


def main() -> None:
    main_evals = table_main()
    seeds = table_seeds()
    table_scaling()
    table_fields("gru_full_kin_seq300_roll240_mask_stable_tw3_ft")
    table_events("gru_full_kin_seq300_roll240_mask_stable_tw3_ft")
    llm = table_llm_world()
    table_llm_sft()
    agents = table_agents()
    player = table_llm_player()
    figures(main_evals, seeds)
    numbers(main_evals, seeds, llm, agents, player)


if __name__ == "__main__":
    main()
