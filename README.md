# Super Smash Bros. Melee World Model

## Goal

Build a replay-trained state-based world model for Super Smash Bros. Melee. Given both players' state and controller inputs at frame $t$, the model predicts frame $t+1$. Open-loop rollout accuracy is measured at 1, 10, and 60 frames.

This repository starts with v1: replay parsing, compact processed data, copy/constant-velocity baselines, and a PyTorch GRU. Later milestones add model-based combo search, opponent modeling, policy training in imagination, and vision-based state estimation.

## Milestones

- [ ] Download and parse 1,000 replays; inspect and smoke-test representative frames.
- [ ] Build replay-level train/validation/test splits and baseline rollouts.
- [ ] Train a GRU and beat the copy-last-frame baseline.
- [ ] Report 1/10/60-frame position error and action-state accuracy.
- [ ] Break down errors for hits, landings, and ledge grabs.
- [ ] Scale to the full replay dataset across one-GPU experiments.

## Architecture

```text
Slippi replay files
  -> replay parser
  -> compact NumPy archives
  -> replay-level PyTorch sequences
  -> GRU world model
  -> 1/10/60-frame rollout evaluation
  -> later policy search and RL training
```

The v1 model receives both players' continuous state and controller inputs. It predicts state deltas with MSE and action-state classes with cross entropy.

## Project Layout

```text
data/       download and parsing scripts; raw/processed data is ignored by Git
src/        parser, dataset, baselines, model, training, and evaluation code
configs/    experiment configurations
runs/        checkpoints and metrics, ignored by Git
notebooks/  plots and analysis
tests/      small parser, dataset, baseline, and model tests
```

## Development Decisions

- **PyTorch for v1:** It is the fastest stack to debug and validate on a single GPU. NeMo RL, NeMo Gym, Megatron-LM, and OpenShell remain future integration points, not dependencies of the initial replay baseline.
- **py-slippi for parsing:** The downloaded replay format is already inspectable with py-slippi. A fallback parser can be added if another edge case or format needs it.
- **Replay-level splitting:** Frames from the same replay never cross train/validation/test boundaries.
- **120-frame sequences:** This bounds memory use while providing enough local context for teacher-forcing experiments.
- **Compact NumPy archives:** Replays are parsed once and stored as arrays for faster repeatable training.
- **Resumable jobs:** Downloads, processing, and training checkpoints preserve progress across LaunchPad session limits.

## Problems and Solutions

- **`py-slippi` enum formatting on Python 3.12:** Printing selected enum objects caused an enum internals error. Parsers read enum integer values instead of relying on string/repr behavior.
- **Optional replay fields:** Some post-frame fields are `None`. The parser converts unavailable values to `NaN` and later removes frames or replays that cannot form valid samples.
- **Malformed replay direction values:** A replay may contain a direction value py-slippi rejects. Batch parsing catches the replay-level exception and continues, keeping one bad replay from stopping the dataset build.
- **Old download manifests:** The original downloader retained stale sampled paths. It now rebuilds a deterministic manifest from the live Hugging Face file listing every run.
- **Accidental large/local files:** `.gitignore` excludes replay data, virtual environments, credentials, cache, checkpoints, logs, and processed arrays.
- **Slow training loader:** An overlapping 120-frame window dataset reopened compressed replay files for every sample and kept the process CPU-bound for over an hour. Replay arrays are now cached and 120-frame windows are strided so smoke runs complete in minutes.

## Current Training Status

Epoch 19 completed on GPU 2. The latest checkpoint reports:

- Train loss: 0.645.
- Validation loss: 0.846.
- 1-frame open-loop position error: 0.871 units.
- 10-frame open-loop position error: 12.201 units.
- 60-frame open-loop position error: 73.441 units.
- Copy-last baseline: 0.0, 0.109, and 0.500 units at 1, 10, and 60 frames.
- Constant-velocity baseline: 0.0, 0.109, and 0.500 units at 1, 10, and 60 frames.
- 1-frame action accuracy: 1.0; 10/60-frame action accuracy: 0.0 in the 20-replay sample.

These are small-sample held-out smoke results, not final 1,000-replay benchmark results. The GRU currently does not beat the copy or constant-velocity position baselines. Remaining v1 work is to improve rollout stability, evaluate more held-out replays, and add event-specific error breakdowns.

## Weighted-Loss Experiment

A 5× position/velocity continuous-loss experiment was tested on GPU 2 for epochs 21–23. It produced validation loss 1.47–1.48, worse than the original epoch-14/19 validation loss near 0.84–0.85. The experiment was terminated and the weighted-loss code was reverted. The original equal-weight objective remains the stable baseline for future tuning.

**Negative — epoch-19 checkpoint lost:** The weighted-loss run wrote into `runs/gru_v1/`, overwriting the equal-weight checkpoints. `latest.pt` is now epoch 23 (val 1.475) and `best.pt` is epoch 21 (val 1.469), both from the reverted experiment. `metrics.jsonl` and `eval.json` still describe the equal-weight run (through epoch 19), so they no longer match the saved weights. Resuming with `--resume runs/gru_v1/latest.pt` would continue the reverted experiment, and with the default `--epochs 20` would not train at all. The equal-weight model must be retrained to recover the epoch-19 baseline; future experiments should use their own `--runs` directory.

## Known Issues

- **Model rollout drops GRU memory:** `src/eval.py` calls the model on one frame at a time without carrying the hidden state, so each rollout step starts from a zero hidden state. This likely contributes to the large 10/60-frame error.
- **Baseline rollouts start at frame 0:** Frame-0 velocity is set to zero by the parser and the opening frames are pre-game, so copy-last and constant-velocity produce identical, near-zero errors. Rollouts should start from in-game frames.
- **Missing-port padding width:** `src/parser.py` pads a missing port's state with 11 values while real states have 12, which would fail when building the frame array.

## Reproducibility

Use deterministic replay sampling and replay-name hashing for split assignment. Save checkpoints in `runs/`, retain configuration with each experiment, and never commit raw replay or training artifacts.

## Repository Workflow

Development uses feature branches, pull requests, and squash merges. Commits do not add AI co-author attribution.
