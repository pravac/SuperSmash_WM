"""RL fine-tuning of an open LLM as a Melee player, inside the dream (group-relative policy gradient).

The LLM plays exactly as in src/llm_player.py: every 10 frames it reads the dreamed state as text and
answers {"move": "<menu item>"}; the opponent replays recorded human inputs. Training starts come from
training replays. Each start is played `--group` times with sampled answers; an episode's advantage is
its return minus the mean return of its group (scaled by the batch std), and every answer in the
episode gets that advantage (REINFORCE with a group baseline, one on-policy step per batch, LoRA).

Evaluation uses the same 512 test episodes as src/llm_player.py (greedy answers), so results pair with
the Nemotron, behavior-cloning, RL-agent and random-move rows of runs/llm_player/nemotron.json.

    python -m src.llm_player_rl --model Qwen/Qwen3.5-9B --runs runs/llm_player_rl/qwen35_9b \\
        --world-model runs/<wm>/best.pt --updates 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import discover_split_files
from src.eval_agent import swap_batch
from src.imagine import load_world_model
from src.llm_player import MACROS, SYSTEM, describe, parse_move, play
from src.llm_sft import load_model
from src.llm_world import name_of
from src.stats import bootstrap, paired
from src.train_agent import in_game_dataset

try:
    from slippi.id import CSSCharacter
except ImportError:  # pragma: no cover
    CSSCharacter = None

KEYS = ("return", "damage_dealt", "damage_taken", "stocks_taken", "stocks_lost")


def test_batch(processed: Path, context: int, horizon: int, episodes: int) -> dict:
    """The exact episodes of src/llm_player.py (same files, loader seed and both points of view)."""
    files = discover_split_files(processed, "test")[:400]
    loader = DataLoader(in_game_dataset(files, context, horizon), batch_size=episodes // 2,
                        shuffle=True, generator=torch.Generator().manual_seed(5), drop_last=True)
    window = next(iter(loader))
    return {key: torch.cat([window[key], swap_batch(window)[key]]) for key in window}


class Player:
    """Turns dreamed states into chat prompts, samples answers and remembers them for the update."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 16):
        self.model, self.tokenizer, self.max_new_tokens = model, tokenizer, max_new_tokens
        stop = model.generation_config.eos_token_id
        self.stop = set(stop if isinstance(stop, list) else [stop]) | {tokenizer.pad_token_id}

    def prompt(self, text: str) -> list[int]:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        return self.tokenizer(rendered, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def answer(self, prompts: list[list[int]], sample: bool, chunk: int = 128) -> list[list[int]]:
        self.model.eval()
        answers = []
        for start in range(0, len(prompts), chunk):
            part = prompts[start:start + chunk]
            width = max(map(len, part))
            ids = torch.tensor([[self.tokenizer.pad_token_id] * (width - len(p)) + p for p in part], device="cuda")
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in part], device="cuda")
            output = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=self.max_new_tokens,
                                         do_sample=sample, temperature=1.0 if sample else None, top_p=None, top_k=None,
                                         pad_token_id=self.tokenizer.pad_token_id)
            for row in output[:, width:].tolist():
                kept = []
                for token in row:
                    kept.append(token)
                    if token in self.stop:
                        break
                answers.append(kept)
        return answers

    def chooser(self, batch: dict, horizon: int, sample: bool, record: list | None):
        characters = [[name_of(CSSCharacter, c) for c in row] for row in batch["character"].tolist()]
        stages = batch["stage"].reshape(-1).tolist()

        async def choose(raw, action, step, alive, moves):
            live = [i for i in range(raw.shape[0]) if alive[i] > 0]
            prompts = [self.prompt(describe(raw[i], action[i].tolist(), characters[i], stages[i], step, horizon,
                                            moves[i])) for i in live]
            answers = self.answer(prompts, sample)
            choices = ["wait"] * raw.shape[0]
            for i, prompt, answer in zip(live, prompts, answers):
                choices[i] = parse_move(self.tokenizer.decode(answer, skip_special_tokens=True))
                if record is not None:
                    record.append((i, prompt, answer))
            return choices
        return choose


def log_probs(model, pad_id: int, items: list[tuple[list[int], list[int]]]) -> torch.Tensor:
    """Sum of log-probabilities of each answer given its prompt (left padded, with gradient)."""
    longest = max(len(a) for _, a in items)
    width = max(len(p) for p, _ in items) + longest
    ids, mask, targets = [], [], []
    for prompt, answer in items:
        sequence = prompt + answer + [pad_id] * (longest - len(answer))
        valid = [1] * (len(prompt) + len(answer)) + [0] * (longest - len(answer))
        ids.append([pad_id] * (width - len(sequence)) + sequence)
        mask.append([0] * (width - len(sequence)) + valid)
        targets.append(answer + [-100] * (longest - len(answer)))
    ids, mask = torch.tensor(ids, device="cuda"), torch.tensor(mask, device="cuda")
    targets = torch.tensor(targets, device="cuda")
    # Answers occupy the last `longest` positions; their logits come from the position before each token.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=longest + 1).logits[:, :-1].float()
    chosen = torch.gather(logits.log_softmax(-1), 2, targets.clamp(min=0)[..., None])[..., 0]
    return (chosen * (targets >= 0)).sum(1)


def evaluate(player: Player, world, batch: dict, args, device) -> dict:
    started = time.time()
    result = asyncio.run(play(world, batch, args.context, args.horizon, args.decision_every, device,
                              player.chooser(batch, args.horizon, sample=False, record=None)))
    result["seconds"] = time.time() - started
    return result


def summarize(result: dict, reference: dict) -> dict:
    count = len(result["return"])
    summary = {key: bootstrap(result[key]) for key in KEYS}
    summary.update(episodes=count, fallbacks=result["fallbacks"], seconds=result.get("seconds"))
    moves = [m for episode in result["moves"] for m in episode]
    summary["move_counts"] = {m: moves.count(m) for m in sorted(set(moves))}
    summary["paired_return_minus"] = {name: paired(result["return"], np.array(reference["per_episode"][name]["return"][:count]))
                                      for name in reference["per_episode"]}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", type=Path, help="Start from (and keep training) this LoRA adapter")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/replays_20k"))
    parser.add_argument("--reference", type=Path, default=Path("runs/llm_player/nemotron.json"))
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=180)
    parser.add_argument("--decision-every", type=int, default=10)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--starts", type=int, default=16, help="Training starts per update")
    parser.add_argument("--group", type=int, default=4, help="Sampled episodes per start")
    parser.add_argument("--answers-per-update", type=int, default=256, help="Answers in each gradient step")
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-episodes", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.runs.mkdir(parents=True, exist_ok=True)
    (args.runs / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    device = torch.device("cuda")
    world = load_world_model(args.world_model, device)
    model, tokenizer = load_model(args.model, args.adapter, trainable=True)
    player = Player(model, tokenizer)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)
    reference = json.loads(args.reference.read_text())
    evaluation = test_batch(args.processed, args.context, args.horizon, args.eval_episodes)
    train_loader = DataLoader(in_game_dataset(discover_split_files(args.processed, "train"), args.context, args.horizon),
                              batch_size=args.starts, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                              drop_last=True)
    train_windows = iter(train_loader)
    log = (args.runs / "metrics.jsonl").open("a")
    evaluations = {}

    def run_eval(update: int) -> None:
        with torch.no_grad():
            result = evaluate(player, world, evaluation, args, device)
        summary = summarize(result, reference)
        evaluations[update] = summary
        row = {"eval_update": update, "return": summary["return"]["mean"], "return_low": summary["return"]["low"],
               "return_high": summary["return"]["high"], "stocks_taken": summary["stocks_taken"]["mean"],
               "stocks_lost": summary["stocks_lost"]["mean"], "fallbacks": summary["fallbacks"],
               "seconds": summary["seconds"]}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        (args.runs / "eval.json").write_text(json.dumps(
            {"evaluations": evaluations, "per_episode": {str(update): {k: np.round(result[k], 5).tolist() for k in KEYS}}},
            indent=2))

    run_eval(0)
    started = time.time()
    for update in range(1, args.updates + 1):
        tick = time.time()
        window = next(train_windows)
        batch = {key: value.repeat_interleave(args.group, 0) for key, value in window.items()}
        record: list = []
        result = asyncio.run(play(world, batch, args.context, args.horizon, args.decision_every, device,
                                  player.chooser(batch, args.horizon, sample=True, record=record)))
        returns = torch.tensor(result["return"]).view(args.starts, args.group)
        centred = returns - returns.mean(1, keepdim=True)
        advantage = (centred / (centred.std() + 1e-6)).view(-1)
        chosen = random.sample(record, min(args.answers_per_update, len(record)))
        chosen = [(i, p, a) for i, p, a in chosen if advantage[i] != 0]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(chosen), args.micro_batch):
            part = chosen[start:start + args.micro_batch]
            weights = torch.tensor([float(advantage[i]) for i, _, _ in part], device="cuda")
            loss = -(weights * log_probs(model, tokenizer.pad_token_id, [(p, a) for _, p, a in part])).sum() / len(chosen)
            loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
        optimizer.step()
        moves = [m for episode in result["moves"] for m in episode]
        counts = np.array([moves.count(m) for m in MACROS], dtype=float) / max(1, len(moves))
        row = {"update": update, "return": float(np.mean(result["return"])),
               "stocks_taken": float(np.mean(result["stocks_taken"])), "stocks_lost": float(np.mean(result["stocks_lost"])),
               "invalid": result["fallbacks"] / max(1, len(record)), "answers": len(record), "trained": len(chosen),
               "move_entropy": float(-(counts[counts > 0] * np.log(counts[counts > 0])).sum()), "grad_norm": norm,
               "seconds": time.time() - tick, "elapsed_hours": (time.time() - started) / 3600}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        if update % 10 == 0 or update == args.updates:
            model.save_pretrained(args.runs / "adapter")
        if update % args.eval_every == 0 or update == args.updates:
            run_eval(update)
    print(f"done in {(time.time() - started) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
