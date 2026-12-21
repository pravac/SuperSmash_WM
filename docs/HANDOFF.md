# Handoff: picking this project up on another machine

Written 2026-12-21. This file says where everything is, how to restore it, and what to do next.
Results and the reasons behind each decision are in `README.md`; the paper is in `paper/`.

## Where things are

| What | Where | Size |
|---|---|---|
| Code, paper, README | this repository (public) | small |
| Checkpoints, evaluation results, training logs, helper scripts (`runs/`, `logs/`) | private repository `pravac/SuperSmash_WM-private`, release `runs-2026-12-21` | 5 GB |
| Processed 14K-replay set (`data/processed/replays`, `replays_20k`) | same release | 4.3 GB |
| slippi-ai tier models (bronze to super-gm, ONNX) | same release | 1.6 GB |
| Session transcript and notes | same release (`session_transcript_memory.tar.zst`) | 4 MB |
| Package versions of both Python environments | same release (`venv_freeze.txt`, `venv_slippi_ai_freeze.txt`) | small |
| API keys (`.env`) | same release (`dotenv.txt`) | small |
| Processed 68K-replay set (`data/processed/replays_full`) | private repository, release `processed-full-2026-12-21` | 20 GB |

The files are release assets: on GitHub open the private repository and click **Releases**; the file list of the repository itself only shows a README.

Not stored anywhere, on purpose:

- **Raw replays (`data/raw`, 491 GB):** public dataset, `https://huggingface.co/datasets/erickfm/slippi-public-dataset-v3.7`. `data/download_replays.py` fetches it. Only needed to re-parse; the processed sets above are enough for training and evaluation.
- **Python environments:** rebuild from `requirements.txt` (see below).
- **`.env` in this repository:** it holds API keys and stays git-ignored. A copy is in the private release as `dotenv.txt`; rename it to `.env` in the repository root. It is only needed to start the Nemotron NIM container.
- **slippi-ai per-character models (12 GB):** not used by any experiment.

## Restore

```bash
git clone https://github.com/pravac/SuperSmash_WM.git supersmash && cd supersmash

# Private artifacts (needs `gh auth login` as the repository owner)
mkdir -p ../restore && cd ../restore
gh release download runs-2026-12-21 -R pravac/SuperSmash_WM-private
gh release download processed-full-2026-12-21 -R pravac/SuperSmash_WM-private
sha256sum -c SHA256SUMS_runs.txt SHA256SUMS_full.txt
cd ../supersmash
cat ../restore/runs_logs.tar.zst.part* | zstd -d | tar -x
cat ../restore/processed_20k.tar.zst.part* | zstd -d | tar -x
cat ../restore/processed_full.tar.zst.part* | zstd -d | tar -x
tar -xf ../restore/slippi_ai_tier_models.tar

# Main environment (Python 3.12)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install transformers peft onnxruntime   # LLM fine-tuning and slippi-ai bridge
.venv/bin/python -m pytest tests -q

# Regenerate the paper's tables and figures from runs/
.venv/bin/python paper/make_assets.py
```

Exact package versions are in `venv_freeze.txt` if a newer release breaks something.

**slippi-ai bridge (only for `src/eval_slippi_ai.py`):**

```bash
git clone https://github.com/vladfi1/slippi-ai.git third_party/slippi-ai
git -C third_party/slippi-ai checkout 4344e9d
python3.12 -m venv .venv_slippi_ai
.venv_slippi_ai/bin/pip install -r ../restore/venv_slippi_ai_freeze.txt
```

**Paths:** scripts in `logs/opt/` and `logs/paper/` start with `cd /home/nvidia/Documents/pac/supersmash`. Change that line on a new machine. Checkpoints and result files use relative paths.

**Local LLM server:** the Nemotron 3.5 Super comparisons used a NIM container at `http://localhost:6000/v1`. Only needed to rerun `src/llm_world.py` or `src/llm_player.py`; `--replay` recomputes results from the logged answers without a server.

## The runs that matter

| Role | Run directory |
|---|---|
| Main world model (1.3M parameters; used by agents, LLM comparisons, demo) | `runs/gru_full_kin_seq300_roll240_mask_stable_tw3_ft` |
| Best world model (hidden 512, 3.7M parameters) | `runs/gru512_full_kin_seq300_roll240_mask_stable_tw3_ft` |
| Neutral-ground world model (transformer) | `runs/tf_full_kin_roll60_mask_stable_next` |
| Behavior cloning, no delay | `runs/policy_full` |
| Behavior cloning, delay-trained, larger | `runs/policy_full_h512l3_d22` |
| Best undelayed RL agent | `runs/agent_v7_gru_full_ft_h180` |
| Best delay-trained RL agents (3 seeds, beat slippi-ai) | `runs/agent_v10_big_d22_h180_8k_s7`, `_s8`, `_s9` |
| Same recipe trained in the hidden-512 world model | `runs/agent_v11_wm512_big_d22_h180_8k_s7`, `_s8`, `_s9` |
| Seed study (14K replays) | `runs/paper/` |
| Fine-tuned LLM world models | `runs/llm_sft/` |
| Qwen player trained with RL | `runs/llm_player_rl/` |
| slippi-ai comparison results | `runs/slippi_ai/` (`fair_4096.json`, `neutral_tf.json`, `fair.json`, `phillip.json`) |

## State of the paper

- All numbers come from `runs/` through `paper/make_assets.py`, which writes `paper/tables/*.tex` and `paper/figures/*.pdf`. Some longer results are typed directly into `paper/main.tex`; search for the number in `README.md` to find its source file.
- Compiles with pdfLaTeX (`paper/main.tex`, `paper/refs.bib`). The compiled PDF has not been checked for table overflow.
- Writing rules used so far: no em dashes, little bold, say "test replays the model never saw in training".

## What to do next

1. **Make the hidden-512 model the single main model.** Retrain the RL agents and rerun the LLM and slippi-ai comparisons in it, then switch the demo. About a day on four GPUs. Agents trained in it were not better players (README, slippi-ai section), so expect cleaner presentation, not new conclusions.
2. **Real-game test.** Run the delay-trained agents in Dolphin through libmelee against slippi-ai and the built-in CPUs. Needs a legally obtained game image. This is the largest gap in the evidence.
3. **Respawns and items.** The dream ends at the first lost stock and has no projectiles or items in its state. Adding them would allow full matches.
4. **Stochastic model.** The RSSM baseline diverged on one seed with rollout training. A working stochastic model would address long-horizon chaos.
5. **More data for the LLM world models.** 16K examples gave 9% over 4K. A 64K run would show whether the trend continues.

## Costs, for planning

| Job | Time on one H100 |
|---|---|
| GRU 256 on 68K replays, 6 epochs | about 12 h |
| 5-second fine-tune, 2 epochs | 6 to 7 h |
| GRU 512 on 68K replays, 6 epochs | 13.5 h |
| Behavior cloning, 4 epochs | 3 to 4 h |
| RL agent, 8,000 iterations at horizon 180 | about 3 h |
| slippi-ai evaluation, 4,096 episodes, per model | 45 min (CPU-bound) |
| Qwen3.5-9B LoRA, 16K examples | 7.4 h |

Set `OMP_NUM_THREADS=16 MKL_NUM_THREADS=16` for every job when several run at once; without it they oversubscribe the CPU and run 3 to 6 times slower.
