"""Fine-tune an open LLM to be a Melee world model (LoRA SFT), then score it like src/llm_world.py.

Training examples use exactly the zero-shot prompt from src/llm_world.py (30 frames of state as text plus
both players' next 60 inputs), and the answer is what really happened 1, 10 and 60 frames later, as JSON.
Examples come from training replays only. Evaluation uses the same 200 test rollouts as src/llm_world.py,
so results are paired with the 120B LLM, the trained world models and the baselines in its output.

    python -m src.llm_sft train --model Qwen/Qwen3.5-9B --examples 6000 --runs runs/llm_sft/qwen35_9b
    python -m src.llm_sft eval --model Qwen/Qwen3.5-9B [--adapter runs/llm_sft/qwen35_9b/adapter] \\
        --reference runs/llm_world/nemotron.json --output runs/llm_sft/qwen35_9b/eval_sft.json

Reasoning is switched off (enable_thinking=False) for training and evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.dataset import discover_split_files
from src.llm_world import (HORIZONS, SYSTEM, answer_of, build_problem, load, parse_answer, pick_rollouts, score)
from src.stats import bootstrap, paired


def load_model(name: str, adapter: Path | None = None, trainable: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0})
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig, get_peft_model
        # Mamba layers' out_proj and conv1d are not LoRA-compatible in peft; target every other projection.
        targets = (["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "up_proj", "down_proj"]
                   if model.config.model_type == "nemotron_h" else "all-linear")
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
    if trainable:
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()  # LoRA weights in fp32; the frozen model stays bf16
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model, tokenizer


def prompt_text(tokenizer, problem: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def training_examples(processed: Path, count: int, history: int, seed: int) -> list[tuple[Path, int]]:
    """Random in-game starts from training replays, at most two per replay."""
    files = discover_split_files(processed, "train")
    chosen = pick_rollouts(files, count, 60, seed)
    if len(chosen) < count:
        chosen += pick_rollouts(files, count - len(chosen), 60, seed + 1)
    return chosen


def train(args) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.runs.mkdir(parents=True, exist_ok=True)
    (args.runs / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    model, tokenizer = load_model(args.model, trainable=True)
    model.print_trainable_parameters()
    examples = training_examples(args.processed, args.examples, args.history, args.seed)
    print(f"{len(examples)} training examples", flush=True)

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)
    steps = math.ceil(len(examples) / args.accumulate)
    warmup = max(1, int(0.03 * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    model.train()
    started, running, log = time.time(), [], (args.runs / "metrics.jsonl").open("a")
    order = list(range(len(examples)))
    random.shuffle(order)
    tokens = 0
    for index, item in enumerate(order):
        path, start = examples[item]
        replay = load(path)
        prompt = prompt_text(tokenizer, build_problem(replay, start, args.history, 1))
        answer = json.dumps(answer_of(replay, start)) + tokenizer.eos_token
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prompt_ids + answer_ids], device="cuda")
        labels = torch.tensor([[-100] * len(prompt_ids) + answer_ids], device="cuda")  # loss on the answer only
        tokens += ids.shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=labels).loss
        (loss / args.accumulate).backward()
        running.append(float(loss))
        if (index + 1) % args.accumulate == 0 or index + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step = (index + 1 + args.accumulate - 1) // args.accumulate
            if step % 10 == 0 or step == steps:
                elapsed = time.time() - started
                row = {"step": step, "steps": steps, "loss": float(np.mean(running)), "lr": schedule.get_last_lr()[0],
                       "tokens_per_second": tokens / elapsed, "elapsed_hours": elapsed / 3600}
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                running = []
            if step % 200 == 0:
                model.save_pretrained(args.runs / "adapter")
    model.save_pretrained(args.runs / "adapter")
    print(f"done in {(time.time() - started) / 3600:.2f} h", flush=True)


@torch.no_grad()
def evaluate(args) -> None:
    model, tokenizer = load_model(args.model, args.adapter)
    model.eval()
    reference = json.loads(args.reference.read_text())
    test = pick_rollouts(discover_split_files(args.processed, "test"), args.rollouts, 60, args.seed)
    ids = [[path.stem, start] for path, start in test]
    assert ids == reference["rollout_ids"], "test rollouts differ from the reference run"
    replays = {path: load(path) for path, _ in test}
    name = args.name or ("sft" if args.adapter else "zero-shot")
    responses = args.output.with_suffix(".responses.jsonl").open("w")
    predictions, started = [], time.time()
    for batch_start in range(0, len(test), args.batch_size):
        batch = test[batch_start:batch_start + args.batch_size]
        prompts = [prompt_text(tokenizer, build_problem(replays[path], start, args.history, 1)) for path, start in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        output = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
        for (path, start), row in zip(batch, output[:, encoded["input_ids"].shape[1]:]):
            text = tokenizer.decode(row, skip_special_tokens=True)
            parsed = parse_answer(text)
            predictions.append(parsed)
            responses.write(json.dumps({"method": name, "replay": path.stem, "start": start, "parsed": parsed is not None,
                                        "content": text}) + "\n")
        print(f"{len(predictions)}/{len(test)} in {time.time() - started:.0f}s", flush=True)
    seconds = (time.time() - started) / len(test)

    # Unparsed answers fall back to copy last, as in src/llm_world.py.
    copy = {f"{h}|{m}": np.array(reference["per_rollout"][f"copy_last|{h}|{m}"]) for h in HORIZONS
            for m in ("position", "percent", "action")}
    result = {"parse_rate": float(np.mean([p is not None for p in predictions])), "seconds_per_rollout": seconds,
              "model": args.model, "adapter": str(args.adapter)}
    per_rollout = {}
    for h in HORIZONS:
        scores = [score(p[h], replays[path], start, h) if p is not None else None
                  for p, (path, start) in zip(predictions, test)]
        for metric in ("position", "percent", "action"):
            values = np.array([s[metric] if s is not None else copy[f"{h}|{metric}"][i] for i, s in enumerate(scores)])
            per_rollout[f"{name}|{h}|{metric}"] = values.tolist()
            result[f"{metric}_{h}"] = bootstrap(values)
    gru = reference["per_rollout"]
    key = next(k.split("|")[0] for k in gru if k.startswith("gru_full_kin_seq300_roll240_mask_stable_tw3_ft|"))
    result["paired_vs_world_model"] = {
        f"position_{h}": paired(np.array(per_rollout[f"{name}|{h}|position"])[None], np.array(gru[f"{key}|{h}|position"])[None])
        for h in HORIZONS}
    summary = {"methods": {name: result}, "per_rollout": per_rollout, "rollout_ids": ids}
    args.output.write_text(json.dumps(summary, indent=2))
    print(f"{name}: parsed {result['parse_rate']:.2f} " + " ".join(
        f"pos@{h} {result[f'position_{h}']['mean']:.2f} act@{h} {result[f'action_{h}']['mean']:.2f}" for h in HORIZONS))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "eval"):
        p = sub.add_parser(command)
        p.add_argument("--model", required=True)
        p.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
        p.add_argument("--history", type=int, default=30)
        p.add_argument("--seed", type=int, default=0)
    t = sub.choices["train"]
    t.add_argument("--runs", type=Path, required=True)
    t.add_argument("--examples", type=int, default=6000)
    t.add_argument("--accumulate", type=int, default=8)
    t.add_argument("--learning-rate", type=float, default=1e-4)
    e = sub.choices["eval"]
    e.add_argument("--adapter", type=Path)
    e.add_argument("--name")
    e.add_argument("--reference", type=Path, default=Path("runs/llm_world/nemotron.json"))
    e.add_argument("--rollouts", type=int, default=200)
    e.add_argument("--batch-size", type=int, default=4)
    e.add_argument("--max-new-tokens", type=int, default=600)
    e.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        if args.seed == 0:
            args.seed = 1000  # training examples never reuse the evaluation seed
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
