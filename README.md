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

A 100-batch GPU smoke run completed on GPU 2:

- Batch loss improved from 5.96 to 3.89.
- Validation loss: 3.93.
- 1-frame open-loop position error: 2.38 units.
- 10-frame open-loop position error: 22.29 units.
- 60-frame open-loop position error: 156.61 units.
- Copy-last baseline 60-frame position error: 0.50 units.
- Constant-velocity baseline 60-frame position error: 0.50 units.

These are partial smoke results, not final 1,000-replay benchmark results. The GRU has not converged and must be compared after a full 1,000-replay training run.

## Reproducibility

Use deterministic replay sampling and replay-name hashing for split assignment. Save checkpoints in `runs/`, retain configuration with each experiment, and never commit raw replay or training artifacts.

## Repository Workflow

Development uses feature branches, pull requests, and squash merges. Commits do not add AI co-author attribution.
