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

## Current Training Status (Superseded)

The numbers in this section were measured on entry-countdown frames and are superseded by "Retrained Baseline and Uplift" below.


Epoch 19 completed on GPU 2. The latest checkpoint reports:

- Train loss: 0.645.
- Validation loss: 0.846.
- 1-frame open-loop position error: 0.871 units.
- 10-frame open-loop position error: 12.201 units.
- 60-frame open-loop position error: 73.441 units.
- Copy-last baseline: 0.0, 0.109, and 0.500 units at 1, 10, and 60 frames.
- Constant-velocity baseline: 0.0, 0.109, and 0.500 units at 1, 10, and 60 frames.
- 1-frame action accuracy: 1.0; 10/60-frame action accuracy: 0.0 in the 20-replay sample.

These are small-sample smoke results on replays the model did not train on, not final 1,000-replay benchmark results. The GRU currently does not beat the copy or constant-velocity position baselines. Remaining v1 work is to improve rollout stability, evaluate on more replays the model did not train on, and add event-specific error breakdowns.

## Weighted-Loss Experiment

A 5× position/velocity continuous-loss experiment was tested on GPU 2 for epochs 21–23. It produced validation loss 1.47–1.48, worse than the original epoch-14/19 validation loss near 0.84–0.85. The experiment was terminated and the weighted-loss code was reverted. The original equal-weight objective remains the stable baseline for future tuning.

**Negative — epoch-19 checkpoint lost:** The weighted-loss run wrote into `runs/gru_v1/`, overwriting the equal-weight checkpoints. `latest.pt` is now epoch 23 (val 1.475) and `best.pt` is epoch 21 (val 1.469), both from the reverted experiment. `metrics.jsonl` and `eval.json` still describe the equal-weight run (through epoch 19), so they no longer match the saved weights. Resuming with `--resume runs/gru_v1/latest.pt` would continue the reverted experiment, and with the default `--epochs 20` would not train at all. The equal-weight model must be retrained to recover the epoch-19 baseline; future experiments should use their own `--runs` directory.

## Evaluation Fixes (Improvement)

Fixed the three issues found in review:

- **GRU memory in rollouts:** `MeleeWorldModel.forward` now accepts and returns the GRU hidden state. `src/eval.py` reads 60 real context frames to build the hidden state, then rolls out open-loop while carrying it forward.
- **In-game start points:** Rollouts (model and baselines) start at 20 evenly spaced in-game frames per replay, after the ~123-frame entry countdown, and cover all 78 test replays (about 1,400 rollouts) instead of frame 0 of 20 replays. Copy-last action accuracy is also reported.
- **Parser padding:** Missing ports are padded with 12 state values, and frame validity checks all 12 fields.

**Negative — earlier benchmarks were not meaningful:** All results before this fix measured the frozen entry countdown, where nothing moves. Re-evaluated on in-game frames, the baselines are much harder to beat:

| Position error (test) | 1 frame | 10 frames | 60 frames |
|---|---|---|---|
| Copy-last | 1.13 | 10.86 | 41.48 |
| Constant-velocity | 0.30 | 9.22 | 77.37 |
| Weighted-loss GRU, epoch 23 (reverted) | 1.26 | 14.73 | 84.01 |

Re-running the new evaluation overwrote the old `runs/gru_v1/eval.json`; its countdown-frame numbers are kept in "Current Training Status" above.

**Training bookkeeping:** `src/train.py` now saves `best.pt` by validation loss, computes train-split normalization stats when a run folder has none, and writes `args.json` so each run keeps its configuration.

## Retrained Baseline and Uplift

**Uplift** is the percent reduction in test position error versus a reference: positive means better. `src/eval.py` reports uplift versus copy-last, constant-velocity, and the best baseline at each horizon. `python -m src.compare --reference <eval.json> <eval.json>...` compares runs against a reference run. The reference model is the retrained equal-weight GRU (`best.pt`).

**Retrained equal-weight GRU (`runs/gru_v1_equal/`):** Same settings as the original run (20 epochs, batch 32, lr 1e-3). It reproduced the lost checkpoint: best validation loss 0.855 at epoch 17, versus 0.846 at epoch 19 originally. Training takes about 30 s per epoch on one H100.

**Experiment — delta-normalized targets (`--delta-norm`, `runs/gru_v1_deltanorm/`):** In normalized units, x/y position changes are 100–800× smaller than velocity changes, so the equal-weight MSE barely trains position. This flag scales each field's target change by its own standard deviation. Validation losses are not comparable across these two objectives; use the rollout metrics.

| Run | 1f error | 10f error | 60f error | 1f vs ref | 10f vs ref | 60f vs ref | 1f vs best baseline | 10f vs best baseline | 60f vs best baseline |
|---|---|---|---|---|---|---|---|---|---|
| Equal-weight GRU, best (ref) | 1.19 | 13.07 | 69.24 | +0.0% | +0.0% | +0.0% | -299.0% | -41.8% | -66.9% |
| Equal-weight GRU, latest | 1.20 | 12.71 | 60.51 | -0.8% | +2.8% | +12.6% | -302.2% | -37.9% | -45.9% |
| Delta-norm GRU, best | 0.76 | 14.40 | 99.15 | +36.2% | -10.2% | -43.2% | -154.5% | -56.2% | -139.0% |

Best baselines: constant-velocity at 1 and 10 frames (0.30, 9.22); copy-last at 60 frames (41.48).

- **Improvement:** Delta normalization cuts 1-frame error by 36%.
- **Negative:** Its rollouts drift faster, making 10- and 60-frame error worse. No model beats the best baseline at any horizon yet.
- **Next:** Predict a residual on top of constant-velocity so the model starts from the baseline, and train on multi-step open-loop rollouts so it learns to recover from its own errors.

## Embeddings, Transformer Core, and Per-Field Reporting

**Brief expansion — all state fields are reported:** Besides position and action state, `eval.json` now reports every predicted field at 1/10/60 frames for the model and both baselines. This covers each field's mean absolute error and its uplift versus the better baseline for that field, plus exact-match accuracy for whole-number fields (facing by sign; jumps left, stocks, airborne by rounding). This tracks everything the model must get right before it is played against CPUs or people. To print the tables:
`python -m src.compare --reference runs/gru_v1_equal/eval_best.json --fields <eval.json>...`

**Embeddings (`--embed`), as specified in the v1 brief:** The model now receives each player's action state and character, and the stage, as learned embeddings. Before this, action state was only a prediction target. In rollouts the model reads back its own predicted action state.

**Transformer core (`--core transformer`):** A causal transformer (2 layers, 4 heads, width 256, up to 120 frames of context) is a standard reference architecture for the GRU. It has 1.16M parameters vs 1.00M for the embedded GRU. No open-source Melee next-frame world model was found to compare against directly; public Melee models (slippi-ai, MIMIC, Faynt) predict controller inputs, not game state.

Four variants were trained side by side on GPUs 2–5 with the same settings (20 epochs, batch 32, lr 1e-3, seed 7).

| Run | val loss | 1f pos | 10f pos | 60f pos | 1f vs ref | 10f vs ref | 60f vs ref | action acc 1/10/60 |
|---|---|---|---|---|---|---|---|---|
| Copy-last baseline | — | 1.13 | 10.86 | 41.48 | | | | 0.904 / 0.458 / 0.055 |
| Constant-velocity baseline | — | 0.30 | 9.22 | 77.37 | | | | — |
| GRU, no embeddings (ref) | 0.855 | 1.19 | 13.07 | 69.24 | +0.0% | +0.0% | +0.0% | 0.846 / 0.424 / 0.027 |
| GRU + embeddings | 0.418 | 1.19 | 12.78 | 75.09 | -0.0% | +2.2% | -8.5% | 0.938 / 0.558 / 0.080 |
| Transformer + embeddings | 0.403 | 1.28 | 13.89 | 96.08 | -8.0% | -6.3% | -38.8% | 0.934 / 0.526 / 0.081 |
| GRU + embeddings + delta-norm | — | 0.62 | 12.59 | 109.60 | +47.5% | +3.7% | -58.3% | 0.937 / 0.549 / 0.070 |
| Transformer + embeddings + delta-norm | — | 0.57 | 11.60 | 99.13 | +51.6% | +11.2% | -43.2% | 0.933 / 0.530 / 0.074 |

Validation loss is not comparable across delta-norm and non-delta-norm runs.

- **Improvement — first baseline beaten:** With embeddings, action-state accuracy beats copy-last at every horizon. The action frame counter beats the best baseline at every horizon (+9% to +27%). Facing, jumps left, and airborne accuracy beat copy-last at 10 frames (best: airborne 0.877 vs 0.833).
- **Improvement — loss:** Embeddings halve validation loss (0.855 → 0.40–0.42).
- **Improvement — best overall:** Transformer + embeddings + delta-norm has the best 1- and 10-frame position error and leads on most fields.
- **Negative — continuous fields:** Position, velocity, percent, and hitstun still lose to the best baseline at every horizon. Even at 1 frame, x error is 0.30 vs 0.12 for constant-velocity.
- **Negative — long rollouts:** By 60 frames most fields fall behind copy-last, and delta-norm and the transformer drift furthest in position.
- **Negative — 49 empty replays:** 49 of 688 processed replays have zero valid frames, so training uses 639. Cause not yet investigated.
- **Next:** Predict a residual on top of constant-velocity so 1-frame position starts at baseline quality, then train on multi-step open-loop rollouts to reduce drift.

## Kinematic Targets and Rollout Training

**`--kinematic`:** The parser defines velocity as the per-frame change in position, so next position = current position + next velocity exactly. With this flag the model predicts the velocity change and position follows from it (`src/dynamics.py`). A zero velocity change then reproduces constant-velocity.

**`--rollout-steps K`:** The last K frames of each 120-frame training window are predicted open-loop. The model is fed its own predicted state and action state and is penalized for the accumulated error, in the same units as the delta-normalized loss. The rest of the window is still teacher-forced.

Checkpoints now record these settings (`target_config`), and evaluation reads them automatically.

All four runs: embeddings, delta-norm, kinematic, gradient-norm clip 1.0, 20 epochs, GPUs 2–5. Rollout training costs about 2× (GRU) and 3× (transformer) the training time.

| Run | 1f pos | 10f pos | 60f pos | vs best baseline 1/10/60 | action acc 1/10/60 |
|---|---|---|---|---|---|
| Best baseline | 0.30 | 9.22 | 41.48 | | copy-last: 0.904 / 0.458 / 0.055 |
| Transformer + emb + delta-norm (previous best) | 0.57 | 11.60 | 99.13 | -93% / -26% / -139% | 0.933 / 0.530 / 0.074 |
| Transformer, kinematic | 0.70 | 19.77 | 152.14 | -135% / -115% / -267% | 0.932 / 0.527 / 0.062 |
| GRU, kinematic | 0.88 | 17.01 | 235.97 | -196% / -85% / -469% | 0.937 / 0.546 / 0.059 |
| Transformer, kinematic + 10-step rollout | 1.32 | 27.32 | 163.43 | -345% / -196% / -294% | 0.914 / 0.545 / 0.117 |
| **GRU, kinematic + 10-step rollout** | 1.63 | **7.26** | **36.82** | -449% / **+21%** / **+11%** | 0.903 / **0.655** / **0.221** |

- **Improvement — first position win:** GRU + kinematic + 10-step rollout training (`runs/gru_kin_roll10/`) beats the best baseline on position at 10 frames (+21%) and 60 frames (+11%). That's +44% and +47% vs the reference GRU.
- **Improvement — 60-frame fields:** The same model beats the best baseline at 60 frames on x (+7%), y (+12%), vertical velocity (+3%), shield (+10%), jumps left (+5%), airborne (+18%), and action frame counter (+22%). Airborne accuracy is 0.721 vs 0.596, jumps-left accuracy 0.533 vs 0.480.
- **Improvement — action state:** Its action accuracy is 0.655 vs 0.458 at 10 frames and 0.221 vs 0.055 at 60 frames (4× copy-last).
- **Negative — 1-frame accuracy:** Rollout training trades away 1-frame accuracy: 1.63 position error vs 0.30 for constant-velocity, worse than every earlier model. Percent, stocks, and facing also still lose at 60 frames.
- **Negative — kinematic alone:** Without rollout training, kinematic targets made 10- and 60-frame drift worse for both cores. Their 1-frame x error (0.47) is still worse than constant-velocity (0.12). Respawn teleports create huge one-frame "velocities" that likely dominate the velocity MSE.
- **Negative — transformer + rollout:** The transformer did not benefit from rollout training (60f: 163 vs 37 for the GRU). Likely cause: it learns absolute positions within the window. Training rollouts always occupy positions 110–119, while evaluation rollouts occupy 60–119, so most evaluated positions were never trained open-loop.
- **Next:** Longer rollout training for the GRU (30–60 steps). A robust loss or masking of respawn frames for 1-frame accuracy. Randomized rollout start positions for the transformer.

## Teleport Mask, Longer Rollouts, and Event Breakdown

**Teleport mask (`--max-speed 20`):** 99.9% of frames move under 12 units. Respawns teleport a character 200–300 units in one frame (about 0.03% of frames), and in squared error those frames dominate the velocity loss. The mask leaves those frames out of the state loss. In rollout training it also leaves out every later step of that rollout. Evaluation is unchanged and still includes respawns.

**Event breakdown and error curve:** `eval.json` now holds position error for every horizon 1–60 (`position_error_curve`). It also holds position error grouped by event in each test window (`events`): hit (percent rose), landing (airborne 1→0), ledge grab (action state 252), respawn (teleport >20 units), or none. `python -m src.compare --events` prints the tables. `python -m src.plot_results` draws error vs horizon; the current figure is `docs/error_vs_horizon.png`.

All runs: GRU, embeddings, delta-norm, kinematic, gradient clip 1.0, 20 epochs.

| Run | 1f | 10f | 60f | vs best baseline 10/60 | action acc 60f | fields beating best baseline at 60f |
|---|---|---|---|---|---|---|
| Best baseline | 0.30 | 9.22 | 41.48 | | 0.055 (copy-last) | |
| roll10 | 1.63 | 7.26 | 36.82 | +21% / +11% | 0.221 | 7 of 12 |
| roll10 + mask | 0.94 | 6.42 | 36.02 | +30% / +13% | 0.265 | 8 of 12 |
| roll30 | 2.23 | 6.60 | **26.89** | +28% / **+35%** | 0.321 | 8 of 12 |
| **roll30 + mask** | 1.49 | **6.12** | 28.62 | **+34%** / +31% | **0.355** | **9 of 12** |

Position error at 10 frames by event (uplift vs best baseline):

| Run | hit | landing | ledge grab | respawn | none |
|---|---|---|---|---|---|
| roll10 | +11% | +34% | +25% | +35% | +10% |
| roll30 | +20% | +36% | +27% | +58% | +17% |
| roll30 + mask | +23% | +39% | +32% | +2% | +34% |

- **Improvement — mask:** Leaving teleports out cuts 1-frame error by 42% and 10-frame error by 12% at 10 rollout steps. It also makes long rollout training stable: a 60-step run without the mask swung between losses of about 85 and 31,000 and was stopped (`runs/gru_kin_roll60_unstable/`).
- **Improvement — 30-step rollouts:** 60-frame position error drops to 26.9 (+35% vs best baseline, +61% vs reference GRU). With the mask, 60-frame action accuracy reaches 0.355 (6.5× copy-last). Nine of 12 fields beat the best baseline at 60 frames: x +34%, y +23%, vertical velocity +29%, shield +35%, facing +4%, jumps left +31%, hitstun +10%, action frame +33%, airborne +30%.
- **Improvement — events:** At 10 and 60 frames, every 30-step model beats the best baseline in every event group. The largest gains are landings (+36–39% at 10f) and ledge grabs (+27–32%).
- **Trade-off — respawns:** The unmasked model learned respawns (+58% at 10f, +75% at 60f) because it is trained on them. The masked model is better everywhere else but no better than baselines on respawns.
- **Negative:** 1-frame position error still loses to constant-velocity in every run (best 0.94 vs 0.30). At 60 frames, percent (−37%), stocks (−18%), and horizontal velocity (−3%) still lose. Best epochs are 18–19 of 20, so the models are not converged.
- **Negative — old replay format:** The 49 empty replays were Slippi 1.x files, which lack jumps, hitstun, and airborne. The parser now rejects replays before 2.0 explicitly and never saves empty files. The original 688-file processed set is left unchanged so results stay comparable.

## Scaling Up

The Hugging Face dataset has 221,943 replays, not the ~95K the brief estimated. Downloads (`--workers`, written straight to their final path) and parsing (`--workers`, process pool) now run in parallel. The parser records filtered replays in `_filtered.txt` so reruns skip them. Splits are computed from filenames and replays load in parallel threads, so a 20K-replay set loads quickly. The 20K-replay set is parsed into `data/processed/replays_20k/` and kept separate from the original set.

## Stable Rollout Training

**Negative — divergence:** Two runs on the earlier recipe diverged. A hidden-512 GRU with 30-step masked rollouts went from validation loss 10 to 815 by epoch 4 (`runs/gru512_kin_roll30_mask_diverged/`). A 60-step masked rollout swung between 97 and 894 (`runs/gru_kin_roll60_mask_diverged/`). In rollout training the model reads its own predictions, so one bad step pushes the state out of distribution. Squared error then rewards ever-larger corrections; gradient clipping bounds the step size but not this feedback loop.

**Stable recipe:**
- `--rollout-huber`: Huber loss on rollout steps (squared under 1, linear above).
- `--state-clamp 20`: the fed-back normalized state is clamped to ±20 std.
- `--lr-schedule cosine`: 2% linear warmup, then cosine decay to 5% of peak.
- Batches with a non-finite loss are skipped and counted (`skipped_batches`).

No batch has been skipped so far.

| Run (688 replays, mask, 20 epochs) | 1f | 10f | 60f | vs best baseline 10/60 | action acc 10f / 60f | fields beating best baseline at 60f |
|---|---|---|---|---|---|---|
| Best baseline | 0.30 | 9.22 | 41.48 | | 0.458 / 0.055 | |
| roll30 (previous recipe) | 1.49 | 6.12 | 28.62 | +34% / +31% | 0.660 / 0.355 | 9 of 12 |
| roll30, stable | **0.78** | **5.42** | 27.16 | **+41%** / +35% | **0.734** / 0.408 | 9 of 12 |
| **roll60, stable** | 0.90 | 5.48 | **24.31** | +41% / **+41%** | 0.733 / **0.524** | **10 of 12** |

- **Improvement — stable recipe:** On the same data, it is better on every headline metric: 1-frame error −48%, 10f −11%, 60f −5%, 60f action accuracy +15%. It also makes 60-step rollout training possible.
- **Improvement — 60-step rollouts (`runs/gru_kin_roll60_mask_stable/`):** This is the best small-set model. Position error is +41% vs the best baseline at both 10 and 60 frames (+65% vs the reference GRU at 60f). 60-frame action accuracy is 0.524, 9.5× copy-last. At 60 frames it beats the best baseline on 10 of 12 fields: x +43%, y +38%, horizontal velocity +48%, vertical velocity +40%, shield +52%, facing +22%, jumps left +47%, hitstun +32%, action frame +39%, airborne +49%. By event at 60f: hits +34%, landings +43%, ledge grabs +44%, quiet windows +49%.
- **Negative:** 1-frame position error still loses to constant-velocity (0.78–0.90 vs 0.30). Percent and stocks still lose at 60f (−6% each). Validation loss flattens from about epoch 14 on 688 replays, the first sign of overfitting.
- **Negative — Kirby action states:** On the 14K-replay set, both first runs crashed with a CUDA device-side assert. Kirby's copy abilities use action-state IDs up to 536, beyond the 525-class vocabulary; 7 of 14,100 replays contain them. The vocabulary is now part of `model_config` (`--action-classes`, default 1024; old checkpoints keep 525). Training checks the range at startup and exits with a clear message.

## Scaled Training (14K Replays)

The 20K-replay download yielded 15,069 eligible replays. 969 are the same game stored under both characters' folders, leaving 14,100 unique replays (11,246 train / 1,377 val / 1,477 test), 20× the original set. Only 10 were malformed. Splits are by replay-name hash, so the original 78 test replays are also test replays here, and no original test game is in the scaled training set.

Both runs: stable recipe, 30-step rollouts, batch 64, 8 epochs, about 17 min per epoch on one H100.

| Run (original 78-replay test set) | 1f | 10f | 60f | vs best baseline 10/60 | action acc 10f / 60f | fields beating best baseline at 60f |
|---|---|---|---|---|---|---|
| Best baseline | 0.30 | 9.22 | 41.48 | | 0.458 / 0.055 | |
| roll60 stable, 688 replays | 0.90 | 5.48 | 24.31 | +41% / +41% | 0.733 / 0.524 | 10 of 12 |
| roll30 stable, 14K, no mask | 0.74 | 6.16 | 24.21 | +33% / +42% | 0.805 / 0.542 | 11 of 12 |
| **roll30 + mask stable, 14K** | **0.44** | **4.72** | **21.72** | **+49% / +48%** | **0.837 / 0.587** | **11 of 12** |

On the larger 1,477-replay test set (29,540 rollouts), the masked 14K model scores +47% at 10f and +40% at 60f vs the best baseline (5.37 and 24.83 position error), so the gain generalizes.

- **Improvement — more data:** Going from 688 to 14K replays brings the best model to +49% (10f) and +48% (60f) on position. 1-frame error falls to 0.44 (vs 0.78 with the same recipe on 688 replays). 60-frame action accuracy is 0.587, 10.7× copy-last. Validation loss was still falling in the last epoch, so more data and epochs should help further.
- **Improvement — fields:** At 60 frames, 11 of 12 fields beat the best baseline: x +50%, y +44%, horizontal velocity +56%, vertical velocity +48%, percent +7% (losing before scaling), shield +64%, facing +45%, jumps left +57%, hitstun +36%, action frame +52%, airborne +59%.
- **Improvement — events (original test, 60f):** hits +41%, landings +50%, ledge grabs +51%, quiet windows +60%.
- **Trade-off — mask:** Without the mask, the 14K model predicts respawns +75–85% better than baselines, but is weaker on everything else (60f position +42% vs +48%).
- **Improvement — one-step weight (`--teacher-weight 10`, 688 replays, 60-step):** 1-frame error falls 41% (0.90 → 0.53) while 10- and 60-frame error barely move (5.81 and 24.47).
- **Negative:** 1-frame position still loses to constant-velocity (0.44 vs 0.30), mostly on y. Stocks still lose at 60f (−9%).

## 60-Step Rollouts on 14K Replays

Same data and stable recipe as the 14K runs above, but with 60-step rollouts (`--rollout-steps 60`), so training covers the full evaluation horizon. 8 epochs, about 30 min per epoch.

| Run | test set | 1f | 10f | 60f | vs best baseline 10/60 | action acc 10f / 60f |
|---|---|---|---|---|---|---|
| roll30 + mask, 14K | original 78 | 0.44 | 4.72 | 21.72 | +49% / +48% | 0.837 / 0.587 |
| **roll60 + mask, 14K** | original 78 | 0.95 | **3.51** | **17.36** | **+62% / +58%** | **0.854 / 0.663** |
| roll30 + mask, 14K | 20K (1,477) | 0.60 | 5.37 | 24.83 | +47% / +40% | |
| **roll60 + mask, 14K** | 20K (1,477) | 1.11 | **4.10** | **19.52** | **+60% / +53%** | **0.853 / 0.658** |

- **Improvement — long horizon:** This is the new best model at 10 and 60 frames. 60-frame position error is 17.36 (−20% vs roll30), and 60-frame action accuracy is 0.663, 12× copy-last.
- **Improvement — fields (original test, 60f, vs best baseline):** x +59%, y +56%, horizontal velocity +57%, vertical velocity +51%, percent +13%, shield +69%, facing +59%, jumps left +66%, hitstun +46%, action frame +57%, airborne +66%. The 20K test set gives the same picture to within a few points.
- **Improvement — events (20K test, 60f):** hits +54%, landings +56%, ledge grabs +54%, quiet windows +51%. It also leads at 10f in every event type.
- **Negative — 1 frame:** 1-frame error doubles (0.44 → 0.95), and it is now 3× worse than constant velocity. Longer rollouts trade one-step accuracy for stability. `--teacher-weight 10` previously recovered one-step error at no long-horizon cost; the 14K run with it is in progress.
- **Negative:** Stocks still lose at 60f (−3%), and respawns stay near baseline (+4–8%) because the mask excludes them from the rollout loss.

**Follow-ups on 14K replays (original test set; 20K test set in parentheses):**

| Run | 1f | 10f | 60f | action acc 60f |
|---|---|---|---|---|
| roll60 + mask (best) | 0.95 (1.11) | **3.51 (4.10)** | **17.36 (19.52)** | **0.663** |
| roll60 + mask, `--teacher-weight 10` | 0.50 (0.66) | 3.96 (4.53) | 18.98 (20.91) | 0.628 |
| roll30 + mask, hidden 256 | 0.44 (0.60) | 4.72 (5.37) | 21.72 (24.83) | 0.587 |
| roll30 + mask, hidden 512 | **0.38 (0.54)** | 5.42 (6.06) | 23.27 (25.44) | 0.566 |

- **Trade-off — one-step weight:** At 14K replays, `--teacher-weight 10` cuts 1-frame error by 47% (0.95 → 0.50), but now costs 10–13% at 10 and 60 frames. On 688 replays the long-horizon cost was near zero. It still beats the best baseline by +57% / +54% at 10/60f. A middle setting (`--teacher-weight 3`) is running.
- **Negative — wider GRU:** Hidden 512 (vs 256) reaches lower validation loss (1.19) and the best 1-frame error so far (0.38). However, it rolls out 7–15% worse at 10 and 60 frames, so a lower teacher-forced loss does not mean better open-loop prediction. Width is not the bottleneck at this data size.
- **Improvement — first model to match constant-velocity at 1 frame:** roll30 + mask with `--teacher-weight 10` and 16 epochs reaches 1-frame error 0.30 (0.46 on the 20K test), tying the best baseline. It is also the first model to beat the best baseline on all 12 fields at 60 frames; stocks turns positive (+9%). Validation loss was still falling at epoch 16.
- **Negative — 16 epochs:** That model's 10- and 60-frame error (4.80 / 23.27) is 2–7% worse than the 8-epoch roll30 model without the extra weight, and 60-frame action accuracy drops to 0.552. The extra epochs went to one-step accuracy, not rollouts.

**One-step weight sweep and seed noise (roll60 + mask, 14K, original test; 20K test in parentheses):**

| Run | 1f | 10f | 60f | action acc 60f | fields beating best baseline at 60f |
|---|---|---|---|---|---|
| teacher-weight 1, seed 7 | 0.95 (1.11) | 3.51 (4.10) | 17.36 (19.52) | 0.663 | 11 of 12 |
| teacher-weight 1, seed 8 | 0.95 (1.10) | 3.62 (4.19) | 17.50 (19.40) | 0.672 | 11 of 12 |
| **teacher-weight 3** | **0.62 (0.78)** | **3.63 (4.20)** | **17.89 (20.09)** | **0.641** | **12 of 12** |
| teacher-weight 10 | 0.50 (0.66) | 3.96 (4.53) | 18.98 (20.91) | 0.628 | 11 of 12 |

- **Seed noise:** Two identical runs with different seeds differ by 0–3% in position error and 1% in action accuracy. Gaps under about 3% between runs are within noise.
- **Improvement — teacher-weight 3:** This is the best balance found. It cuts 1-frame error by 35% (0.95 → 0.62), costing only 2–3% at 10/60f (within seed noise). Every field beats the best baseline at 60f; stocks goes from −3% to +11%. It is the recommended setting for playing against the model, and is being trained on the full dataset.
- **Negative — teacher-weight 10:** The extra 1-frame gain (0.62 → 0.50) costs 9–13% at 10/60f, well beyond noise.

**Transformer reference on 14K replays (stable recipe, roll30 + mask, 8 epochs):**

| Run (original test; 20K test in parentheses) | 1f | 10f | 60f | vs best baseline 10/60 | action acc 10f / 60f |
|---|---|---|---|---|---|
| GRU roll30 + mask | 0.44 (0.60) | 4.72 (5.37) | 21.72 (24.83) | +49% / +48% | 0.837 / 0.587 |
| Transformer roll30 + mask | **0.35 (0.50)** | 7.09 (7.29) | 36.66 (37.23) | +23% / +12% | 0.639 / 0.409 |

- **Negative — transformer:** With the same data and recipe, the causal transformer beats the baselines but trails the GRU badly in open loop. It is 50% worse at 10f and 69% worse at 60f, with 60-frame action accuracy 0.409 vs 0.587. Percent and stocks lose to the baseline at 60f. Its validation loss (1.51) is also higher than the GRU's.
- **Improvement — transformer, 1 frame:** Its 1-frame error is 20% lower than the GRU's. As with hidden 512 and teacher-weight 10, gains at one step do not carry over to long rollouts. The GRU stays the main architecture; a 60-step transformer run is in progress to give the reference a fair shot.

**Negative — 90-step rollouts (GRU, teacher-weight 3, 14K):** 1.89 / 6.16 / 19.28 on the original test (2.04 / 6.82 / 20.96 on 20K), worse than 60-step rollouts at every horizon. 1-frame action accuracy falls to 0.82 and stocks lose at 60f (−9%). In a 120-frame window, 90 rollout steps leave only 30 frames of real context, but evaluation burns in 60. Most of each window is spent predicting from the model's own drifting state, at the cost of short-range precision. Longer horizons would need longer windows, not just more rollout steps.

**Transformer with 60-step rollouts (14K replays; original test, 20K test in parentheses):**

| Run | 1f | 10f | 60f | action acc 60f | fields beating best baseline at 60f |
|---|---|---|---|---|---|
| GRU roll60, teacher-weight 1 | 0.95 (1.11) | **3.51** (4.10) | **17.36** (19.52) | **0.663** | 11 of 12 |
| GRU roll60, teacher-weight 3 | 0.62 (0.78) | 3.63 (4.20) | 17.89 (20.09) | 0.641 | 12 of 12 |
| Transformer roll30 | **0.35** (**0.50**) | 7.09 (7.29) | 36.66 (37.23) | 0.409 | 10 of 12 |
| **Transformer roll60** | 0.41 (0.56) | 3.75 (**3.97**) | 18.53 (**18.83**) | 0.642 | **12 of 12** |

- **Improvement — transformer catches up:** With 60-step rollouts, the transformer goes from far behind (36.66 at 60f) to level with the GRU. On the larger 20K test set it is the best model at every horizon: 0.56 / 3.97 / 18.83, against 0.78 / 4.20 / 20.09 for GRU teacher-weight 3. It keeps the transformer's low 1-frame error without extra one-step weight, and every field beats the best baseline at 60f (stocks +27%). Its 30-step result was limited by training horizon, not architecture.
- **Mixed — test sets disagree:** On the original 78 replays, the GRU (teacher-weight 1) still leads at 10 and 60f by 7%. The 20K set (1,477 replays, 29,540 rollouts) is the more reliable of the two, so the transformer is now the preferred architecture. A transformer roll60 run with `--input-next` is training on the full dataset.

**Full dataset:** All 221,941 files in the public dataset are downloaded and parsed. The source stores most games several times (only about 94K distinct replay names), and Slippi <2.0 replays are filtered out, leaving **68,074 unique eligible replays** (54,224 train / 6,805 val / 7,045 test), 4.8× the 14K set. About 1,000 distinct files share a name with another file and are dropped as collisions. The 60-step recipe is training on it (6 epochs).

## Input Timing (`--input-next`)

**Bug found:** Each parsed frame t holds the controller input read during frame t and the state after frame t, so input t is already reflected in state t. The world model predicts state t+1 from state t and input t, so it never sees input t+1, the input that actually produces the frame it predicts. Melee applies an input within the frame it is read: 63% of A presses change the action state that same frame, and only 4% one frame later. In effect the model has a one-frame input lag.

**Fix:** `--input-next` feeds input t+1 alongside state t. It is stored in the checkpoint's `target_config`, and `src.eval` aligns the same way. The default is unchanged, so earlier checkpoints evaluate as before.

**Quick check:** In a short teacher-forced A/B test (688 replays, 600 batches), validation loss improves 3% and 1-frame action accuracy rises from 0.901 to 0.905. That is smaller than expected, because most action-state changes come from the game itself (animations ending, landing) rather than new presses. The fix is still required for RL and live play, where the agent's input must drive the very next frame. A full roll60, teacher-weight 3 run with the fix is training on 14K replays.

**Full result (GRU roll60, teacher-weight 3, 14K replays; original test, 20K test in parentheses):**

| Run | 1f | 10f | 60f | action acc 1f / 10f / 60f |
|---|---|---|---|---|
| input t (old) | 0.62 (0.78) | 3.63 (4.20) | 17.89 (20.09) | 0.945 / 0.847 / 0.641 |
| **input t+1 (`--input-next`)** | **0.58 (0.73)** | **3.46 (4.03)** | **17.43 (19.62)** | **0.977 / 0.889 / 0.698** |

- **Improvement — input timing:** Position error improves 2–7% at every horizon on both test sets; at 1f and 10f that is beyond seed noise. Action-state accuracy improves clearly: 1-frame errors fall from 5.5% to 2.3%, and 60-frame accuracy rises from 0.641 to 0.698. With the real input visible, the model no longer has to guess when a move starts.
- **Negative:** Stocks at 60f drop from +11% to −3% vs the best baseline (11 of 12 fields win instead of 12). This is likely within noise for a field that almost never changes in a 60-frame window, but it is worth watching.
- All new runs use `--input-next`.

## Long-Horizon Drift (`src/eval_long.py`)

Watching the dream-vs-real mode showed what the 1-second metrics hide. The dream drifts well away from the real game over a 10-second clip. Both players' real inputs drive the world model (GRU roll60, teacher-weight 3, `--input-next`) from a real moment, over 200 validation clips:

| Time | median gap | mean gap | median gap, clips without a KO | clips with a real KO so far |
|---|---|---|---|---|
| 0.2 s | 1.6 | 5.1 | 1.7 | 4% |
| 0.5 s | 4.9 | 11.5 | 4.7 | 5% |
| 1 s | 9.5 | 19.2 | 8.9 | 7% |
| 2 s | 22.3 | 32.2 | 21.3 | 11% |
| 5 s | 44.5 | 54.1 | 37.1 | 24% |
| 10 s | 76.4 | 84.6 | 63.5 | 42% |

Gaps are mean distance between dream and real positions, in game units (a character is about 15 wide).

- **Negative — long dreams drift:** The model is accurate for about one second (median under one character-width) and then drifts steadily: 22 units at 2 s, 76 at 10 s.
  - Every model so far was trained and scored at ≤ 1 s.
  - Melee is chaotic: a few units decide hit or miss, after which the two games diverge.
  - The parsed state has no projectiles, items or hitbox details.
  - KOs (42% of clips by 10 s) are not modelled, though clips without a KO still reach 64.
- **Impact:** RL episodes are 1 s long and restart from real states, inside the accurate range. Playing a whole match in the dream is not reliable yet.
- **Next:** `--sequence-length` allows longer training windows. A GRU with 300-frame windows (60 frames of context, 240 rollout steps, i.e. 4 s of its own predictions) is training. Earlier 90-step rollouts failed only because a 120-frame window left 30 frames of context.

**Result — 5-second training windows (`gru20k_kin_seq300_roll240_mask_stable_tw3_next`, 14K replays, 8 epochs):** Long dreams improve a lot, at a cost to short ones. Median dream-vs-real gap on the same 200 clips (`src/eval_long.py`), with two guesses that use no model:

| Median gap | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| Guess: stays where it started | 34.8 | 49.6 | 60.6 | 71.0 |
| Guess: stage centre | 46.7 | 47.3 | 41.0 | 43.6 |
| GRU roll60, 14K (1-second windows) | 9.5 | 22.3 | 44.5 | 76.4 |
| GRU roll60, 68K (1-second windows) | **8.3** | 17.7 | 37.2 | 52.2 |
| **GRU roll240, 14K (5-second windows)** | 12.8 | 17.8 | **21.4** | **23.2** |

- **Improvement — long dreams:** 10-second drift falls 3.3× (76 → 23) against the same-data model, and the gap almost stops growing after 2 s. This is not hedging: the dreamed characters stay as spread out around the stage as the real ones (median 41 vs 44 units from centre at 10 s).
- **Negative — the 1-second-window models are worse than a constant guess after about 5 s.** The 68K model's dream drifts outward (57.7 units from centre at 10 s vs 43.6 real), so "stage centre" beats it at 10 s (43.6 vs 52.2).
- **Negative — short horizons get worse:** On the 78-replay test, 10-frame error is 5.34 vs 3.46 (−54%) and 60-frame 18.70 vs 17.43 (−7%). The 0.2–1 s gaps above are also higher. The 1-frame error is unchanged (0.56).
- **Next:** `--init-from` (new) starts training from an existing checkpoint's weights with a fresh optimizer and schedule. The 68K roll60 model is being fine-tuned on 5-second windows for 2 epochs, aiming for both the full model's short-range accuracy and long-window stability.

**Result — fine-tuning the 68K model on 5-second windows (`gru_full_kin_seq300_roll240_mask_stable_tw3_ft`):** `--init-from` the 68K roll60 GRU, then 2 epochs of 300-frame windows (240 rollout steps, teacher-weight 3, lr 3e-4 cosine), about 7 hours on one GPU. This gets most of both models' strengths:

| | 1 frame | 10 frames | 60 frames | gap at 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|---|---|
| GRU roll60, 68K | 1.06 | **3.03** | 15.41 | **8.3** | 17.7 | 37.2 | 52.2 |
| GRU roll240, 14K, from scratch | **0.56** | 5.34 | 18.70 | 12.8 | 17.8 | 21.4 | **23.2** |
| **GRU roll60 68K → roll240 fine-tune** | 0.70 | 3.45 | **15.07** | 9.0 | **15.3** | **21.3** | 24.9 |

The first three columns are test-set error on the 78 original test replays; the rest are median dream-vs-real gaps over 10-second clips.

**Negative — a second fine-tune adds almost nothing (`..._tw3_ft2`):** 2 more epochs from the fine-tuned model at lr 1e-4.
- **Short horizons:** 1-frame error 0.75 (was 0.70), 10-frame 3.44 (3.45), 60-frame 14.95 (15.07).
- **Long horizons:** median 10-second gap 26.6 (was 27.8 on the same 300 clips); mean paired change 0.8 [-0.2, 1.8], not significant. At 5 s it is 0.8 [0.1, 1.6] lower.
- **Decision:** The first fine-tune stays the main model; RL agents and all comparisons use it.

**Improvement — a bigger GRU (hidden 512, 3.7M parameters) is better on everything:** same recipe, `gru512_full_kin_roll60_mask_stable` (6 epochs, 13.5 h), then the same 5-second fine-tune, `gru512_full_kin_seq300_roll240_mask_stable_tw3_ft` (2 epochs, 6 h).

| 1,477 test replays | 1 frame | 10 frames | 60 frames | action acc 60f | uplift vs best baseline | gap at 10 s |
|---|---|---|---|---|---|---|
| GRU 256, 1-s windows | 1.21 | 3.55 | 16.98 | 0.690 | +59% | 54.7 |
| GRU 256, 5-s fine-tune (main model) | **0.85** | 3.97 | 16.39 | 0.686 | +60% | 27.8 |
| GRU 512, 1-s windows | 1.09 | **2.96** | 13.45 | **0.747** | +67% | 48.4 |
| **GRU 512, 5-s fine-tune** | 0.87 | 3.15 | **12.80** | 0.745 | **+69%** | **22.4** |

- **60 frames:** 22% [20, 24] lower error than the main model, paired over test replays. 10 frames: 21% [19, 22] lower.
- **10 seconds:** median gap 22.4 against 27.8; mean paired reduction 13% [8, 18] over 300 clips. Dream spread 44.0 against 42.3 real, so no collapse.
- **1 frame:** unchanged (0.87 against 0.85).
- **Meaning:** The 1.3M model was limited by capacity, not by the recipe. Validation loss fell from 1.65 to 1.24 at 1-s windows.
- **Not done:** RL agents, LLM comparisons and the browser demo still use the 256 model. Agents trained in the 512 model do not play better (see the slippi-ai section).

**Improvement — the 512 gain repeats on three seeds (14K replays, `runs/paper/gru512_roll60_s7/8/9`, `logs/opt/gru512_seeds.sh`):**

| 14K replays, 3 seeds, 1,477 test replays | 1 frame | 10 frames | 60 frames | action acc 60f | gap at 10 s |
|---|---|---|---|---|---|
| GRU 256, 1-s rollouts | 1.07 | 4.16 | 19.57 | 0.657 | 72.5 |
| GRU 512, 1-s rollouts | 1.14 | **3.59** | **16.32** | **0.694** | **55.5** |

- **60 frames:** 17% [15, 18] lower, paired on seed means. Seeds are tight: 16.32, 16.33, 16.32.
- **10 frames:** 14% [13, 15] lower.
- **Data vs size:** GRU 512 on 14K replays (16.3) matches GRU 256 on 68K (16.4–17.0).
- **Negative:** 1-frame error is not better (1.14 against 1.07).

**Hidden 1024 (12.1M parameters), 14K replays, three seeds (`logs/opt/gru1024_seeds.sh`, `logs/opt/gru1024_lr_seeds.sh`):**

| 14K replays, 3 seeds | lr | 1 frame | 10 frames | 60 frames | action acc 60f | gap at 10 s |
|---|---|---|---|---|---|---|
| GRU 512 | 1e-3 | 1.14 | 3.59 | 16.32 | 0.694 | 55.5 |
| GRU 1024, per seed (`gru1024_roll60_s*`) | 1e-3 | 2.62 / 1.31 / 0.87 | 13.09 / 7.01 / 5.10 | 38.73 / 27.40 / 21.67 | 0.204 / 0.463 / 0.589 | 96.5 / 76.9 / 82.2 |
| GRU 1024 (`gru1024_lr3e4_roll60_s*`) | 3e-4 | **1.07** | **3.51** | **15.66** | **0.697** | **53.2** (51.0 / 50.4 / 56.5) |

- **Negative — the recipe is unstable at width 1024 with lr 1e-3:** Two of three seeds diverged in the first epochs (validation loss near 70, against 1.6 for GRU 512). The third trained but ended worse than GRU 512.
- **Fix:** lr 3e-4. All three seeds train and agree (15.57, 15.70, 15.72).
- **Improvement, but small:** 60-frame error is 4% [3, 5] lower than GRU 512, for 3.3× the parameters. 256 → 512 gave 17%.
- **Decision:** No full-data 1024 run. GRU 512 is the size to use.

- **Improvement — one model for both:** It has the best 60-frame error yet (15.07; 16.39 on the 20K test vs 16.98), all 12 fields beat the best baseline at 60f, and 10-second drift is 2.1× lower than its starting point (52 → 25). The dreamed characters stay as spread out as the real ones (43 vs 44 units from centre at 10 s), and 2-second drift is the lowest of any model.
- **Negative:** 10-frame error is 14% worse than the roll60 model (3.45 vs 3.03), and 60-frame action accuracy is 0.691 vs 0.696.
- This model now drives every mode of the browser game. An RL fighter is being retrained in it.

## Full Dataset (68K Replays)

GRU roll60 + mask, stable recipe, 6 epochs on 54,224 training replays (about 2 h per epoch):

| Run | test set | 1f | 10f | 60f | vs best baseline 10/60 | action acc 60f |
|---|---|---|---|---|---|---|
| GRU roll60, 14K replays | original 78 | 0.95 | 3.51 | 17.36 | +62% / +58% | 0.663 |
| **GRU roll60, 68K replays** | original 78 | 1.06 | **3.03** | **15.41** | **+67% / +63%** | **0.696** |
| GRU roll60, 14K replays | 20K (1,477) | 1.11 | 4.10 | 19.52 | +60% / +53% | |
| **GRU roll60, 68K replays** | 20K (1,477) | 1.21 | **3.55** | **16.98** | **+65% / +59%** | **0.690** |

| 10-second drift, median gap (`src/eval_long.py`) | 0.2 s | 0.5 s | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|---|
| GRU roll60, teacher-weight 3, `--input-next`, 14K | 1.6 | 4.9 | 9.5 | 22.3 | 44.5 | 76.4 |
| **GRU roll60, 68K** | **1.4** | **3.4** | **8.3** | **17.7** | **37.2** | **52.2** |

- **Improvement — data still pays:** 4.8× more replays cut 10- and 60-frame error by 11–14% on both test sets, the best results yet. 60-frame action accuracy is 0.696, and all 12 fields beat the best baseline at 60f: x +65%, shield +75%, airborne +70%, percent +19%, stocks +8%.
- **Improvement — long dreams:** Median 10-second drift falls 32% (76 → 52 units), even without the input-timing fix.
- **Negative:** 1-frame error is slightly worse (1.06 vs 0.95), consistent with the no-extra-one-step-weight recipe. Validation loss was still falling at epoch 6.
- **Teacher-weight 3 on 68K (old input timing):** 1-frame error 1.06 → 0.75 (original test) and 1.21 → 0.90 (20K test), but 10/60-frame error is 2–5% worse (3.09 / 15.79 and 3.61 / 17.22). This is the same trade-off seen on 14K replays. One-step fields gain the most (shield +37%, facing +16% vs baseline at 1f), and stocks at 60f improve (+27% vs +8%). Plain roll60 stays the long-horizon pick.
- **Next:** The same recipe with teacher-weight 3 and `--input-next` is training on the full dataset as the candidate final GRU world model.

**Overnight full-dataset runs (78-replay test set: 1 / 10 / 60-frame error; then median 10-second drift):**

| Run | 1f | 10f | 60f | 10 s drift |
|---|---|---|---|---|
| GRU roll60 (reference) | 1.06 | 3.03 | 15.41 | 52.2 |
| GRU roll60, teacher-weight 3, `--input-next` | 0.58 | **3.01** | 15.86 | 69.8 |
| Transformer roll60, `--input-next` | **0.34** | 3.25 | 16.82 | |
| GRU roll60 → roll240 fine-tune | 0.70 | 3.45 | **15.07** | **24.9** |

- **Improvement — transformer:** It has the best 1-frame error of any model (0.34) and gains 9% at 60 frames from more data (18.53 → 16.82), but it stays behind the GRU at 60 frames and took about 22 hours.
- **Negative — input-next + teacher-weight 3 on 68K:** It is the best at 10 frames by a hair, but worse at 60 frames, and drifts more over 10 seconds (69.8 vs 52.2). The input-timing gain seen on 14K replays does not carry over to long dreams.
- The long-window fine-tune remains the model of choice.

## Toward RL: Player Policy

**Goal:** practice model-based reinforcement learning. From one player's point of view, the opponent is part of the environment. The world model plus a model of the opponent's behavior is a simulator of that player's world, and an agent can learn by imagining games inside it (Dreamer-style). Plan:

1. **Player policy (behavior cloning).** Predict a player's next controller input from the game so far. This serves as the opponent inside the simulator and as the agent's starting point, so RL does not start from random button mashing.
2. **Reward** from predicted states: damage dealt minus damage taken, plus a large bonus or penalty per stock.
3. **RL in imagination:** start from real replay moments, let the agent act for about 60 frames inside the world model against the policy opponent, and train it with actor-critic.
4. **Check transfer** in real Melee (Dolphin) against CPUs.

**Risk:** an RL agent exploits simulator errors, and the world model's weakest fields are the reward signals. Percent and stocks beat baseline by only about 11%, and respawns are barely modelled. Imagination windows stay short and restart from real states.

**Step 1 (`src/policy.py`, `src/train_policy.py`):**
- **Network:** a GRU over both players' state and action states, the characters and stage, and the player's own previous input. The player never sees the opponent's controller.
- **Outputs:** 17-bin categorical per stick axis, 5-bin trigger, and seven on/off buttons.
- **Data:** every replay is used from both players' points of view.
- **Evaluation:** compares the most likely next input with copy-last (repeat the previous input). Copy-last is right on about 74% of frames because players hold inputs, so the policy is also scored on frames where the input actually changed (about 26% of frames). Those are the real decisions.

**Step 1 result (20K test set, 1,477 replays, both players' perspectives):**

| Model | exact input, all frames | exact input, changed frames | main stick, changed frames | all buttons, changed frames |
|---|---|---|---|---|
| Copy-last | 0.731 | 0.000 | 0.308 | 0.752 |
| Policy, 14K replays | 0.782 | 0.265 | 0.516 | 0.790 |
| Policy, 68K replays | **0.785** | **0.271** | **0.520** | **0.794** |

- **Improvement:** The policy predicts the exact next input (all four stick axes, trigger and all seven buttons) on 27% of the frames where a real player changed their input. Copy-last gets none of those right by definition. It gets the main-stick direction right 52% of the time vs 31%.
- **Negative — data scaling:** 68K replays barely beat 14K (+0.3–0.6 points), so the policy is limited by the model or features, not data. Players' decisions are also inherently unpredictable: the same situation leads to different choices.
- These are greedy (most likely) predictions. When played, the policy samples, which gives human-like variety.

**Steps 2–3 (`src/imagine.py`, `src/train_agent.py`): dreaming and actor-critic.**

- **Episode:** a real 120-frame replay window. The world model, the agent and the opponent read the first 60 frames as real history. Then for 60 imagined frames, the agent (player 0) and the frozen behavior-cloned opponent (player 1) each pick their next input, and the world model predicts the frame.
- **Reward:** 0.01 × (damage dealt − damage taken) + 1 per stock taken − 1 per stock lost.
- **Episode end:** the first stock lost, since the world model does not model respawns.
- **Agent:** starts as a copy of the behavior-cloned policy. A value head on its GRU memory estimates future reward. The actor update uses GAE advantages, and a KL penalty to the frozen behavior-cloned policy keeps play human-like and limits exploitation of world-model errors.
- **Evaluation:** the agent and the unchanged behavior-cloned policy play the same fixed validation starts with the same seed, so any difference is what RL added inside the dream.
- **Smoke run** (400 replays, 60 updates): the end-to-end loop works. Return per 60-frame episode went from −0.002 to +0.0015, about 0.1 percent of net damage, while KL from the behavior-cloned policy stayed around 0.001. The first full run is training.

**KO signal fix:** The world model predicts action states much better than the stock count. In the dream, a character falls off the stage, enters `DEAD_DOWN` and respawns, but the stock count never drops. In 300 real replays, every one of 1,826 stock losses happens on the exact frame the player enters a `DEAD_*` action state (0–10). The reward, the replay test and the game now count a stock as lost when a player enters a death state (or the count drops).
- **Negative — first RL run:** It never saw a KO (0.0 stocks taken in every episode), so it was stopped and kept as `agent_v1_gru20k_next_no_ko_reward`. It is retraining with the fixed reward.

**Replay-opponent test (`src/eval_agent.py`):** The opponent replays a real player's recorded inputs in the dream (it does not react). The agent's side is played by the real player's own recorded inputs, the behavior-cloned policy, or the RL agent. The test also scores the real outcome of the same frames from the replay, which measures how far the dream's reward can be trusted. Results on 4,096 test episodes (60 frames, both perspectives), per episode:

| Agent's side | damage dealt | damage taken | stocks taken | stocks lost |
|---|---|---|---|---|
| Real player's inputs, in the dream | 2.99 | 2.92 | 0.0168 | 0.0190 |
| Behavior-cloned policy, in the dream | 2.63 | 2.86 | 0.0159 | 0.0198 |
| What really happened (replay) | 2.20 | 2.20 | 0.0181 | 0.0181 |

- **Improvement — the dream's reward is trustworthy:** For the same real inputs, the dream's per-episode return correlates 0.82 with the real outcome (0.25 before the KO fix). KOs dominate the return, and the dream's KO rate (0.0168 per episode) is within 8% of the real one (0.0181).
- **Negative — damage is inflated:** The dream deals 36% more damage than really happened (2.99 vs 2.20 for the same inputs; per-episode correlation 0.67). An agent could farm this, so damage is weighted 100× less than a stock.
- An early RL checkpoint trained on the broken reward still dealt more dream damage than the real player against the same recording (3.67 vs 3.01). This is a first sign that RL finds whatever the reward pays for.

**First RL agent with the KO reward (`agent_v2_gru20k_next`):** 3,000 actor-critic updates of 256 dreamed 60-frame episodes, on the input-timing-fixed GRU world model, about 1.5 hours on one GPU.

| Against a real player's recorded inputs (4,096 test episodes) | return | damage dealt | damage taken | stocks taken | stocks lost |
|---|---|---|---|---|---|
| Real player's own inputs | −0.0015 | 2.99 | 2.92 | 0.0168 | 0.0190 |
| Behavior-cloned policy | −0.0053 | 2.66 | 2.80 | 0.0164 | 0.0203 |
| **RL agent** | **+0.0036** | **3.14** | 2.81 | 0.0156 | **0.0154** |

- **Improvement — RL beats imitation and the real player, in the dream:** The RL agent loses 24% fewer stocks than the behavior-cloned policy it started from (0.0154 vs 0.0203), 19% fewer than the real player did in the same spots, and deals 18% more damage. It mostly learned to survive.
- **Improvement — still human-like:** KL from the behavior-cloned policy stayed small (0.019 per frame).
- **Negative — no better at taking stocks:** Stocks taken are unchanged (0.0156 vs 0.0164). Part of the damage gain may come from the dream's inflated damage. Against the behavior-cloned opponent on validation starts, return went from −0.0079 to +0.0055.
**RL agent in the full-dataset world model (`agent_v3_gru_full`):** 2,000 updates on `gru_full_kin_roll60_mask_stable`, starting from the 68K-replay behavior-cloned policy. Replay-opponent test on 8,192 test episodes:

| Against a real player's recorded inputs | return | damage dealt | damage taken | stocks taken | stocks lost |
|---|---|---|---|---|---|
| Real player's own inputs | −0.0004 | 3.11 | 3.07 | 0.0170 | 0.0178 |
| Behavior-cloned policy | −0.0066 | 2.70 | 2.94 | 0.0159 | 0.0201 |
| **RL agent** | **0.0000** | **3.15** | 2.89 | 0.0160 | **0.0186** |
| What really happened (replay) | 0 | 2.22 | 2.22 | 0.0178 | 0.0178 |

- **Improvement — dream return is slightly more trustworthy:** The dream-vs-real return correlation rises to 0.84 (from 0.82).
- **Negative — damage still inflated:** The dream deals 40% more damage than really happened (3.11 vs 2.22 for the same inputs; per-episode correlation 0.74), no better than before, so damage stays down-weighted.
- **Negative — smaller RL gain:** The agent beats the behavior-cloned policy (return 0.0000 vs −0.0066, 7% fewer stocks lost, 17% more damage) but only ties the real player, and loses ground versus `agent_v2` (24% fewer stocks lost). It had fewer updates (2,000 vs 3,000), and a more accurate world model leaves fewer dream quirks to exploit, so part of `agent_v2`'s edge was probably not real. Against the behavior-cloned opponent on validation starts, return went from +0.0021 to +0.0075.

**Longer RL run (`agent_v4_gru_full_4k`):** The same setup with 4,000 updates (about 2 hours on one GPU), on the same 8,192 test episodes:

| Against a real player's recorded inputs | return | damage dealt | damage taken | stocks taken | stocks lost |
|---|---|---|---|---|---|
| Behavior-cloned policy | −0.0066 | 2.70 | 2.94 | 0.0159 | 0.0201 |
| Real player's own inputs | −0.0004 | 3.11 | 3.07 | 0.0170 | 0.0178 |
| RL agent, 2,000 updates | 0.0000 | 3.15 | 2.89 | 0.0160 | 0.0186 |
| **RL agent, 4,000 updates** | **+0.0041** | **3.39** | 2.91 | 0.0167 | **0.0175** |

- **Improvement — more updates pay:** Doubling the updates lifts the return from 0.0000 to +0.0041, now above the real player. The agent loses 13% fewer stocks than the behavior-cloned policy, and stocks taken recover to 0.0167 (from 0.0160). Against the behavior-cloned opponent on validation starts, return rose from +0.0021 to +0.0121. KL stays small (0.030 per frame).
- **Negative:** Part of the damage gain (3.39 vs 3.11) likely rides on the dream's 40% damage inflation. Stocks taken still don't beat the real player. This agent now plays in the browser game.

**Negative — tripling the KO reward (`agent_v5_gru_full_4k_stock3`, `--stock-value 3`, 4,000 updates):** Stocks taken did not rise (0.0165 vs 0.0167 for `agent_v4`), stocks lost were the same (0.0175), and the agent dealt less damage (2.90 vs 3.39). Return at the standard weights was −0.0003, below `agent_v4`'s +0.0041. KOs in a 60-frame dream are rare (about 1 in 60 episodes), so a bigger KO reward mostly adds variance rather than signal. Longer dreams or a learned world-model KO signal are likelier fixes.

**RL fighter in the long-window world model (`agent_v6_gru_full_ft_4k`):** 4,000 updates in `gru_full_kin_seq300_roll240_mask_stable_tw3_ft`. Replay-opponent test in that world model (8,192 test episodes):

| Against a real player's recorded inputs | return | damage dealt | damage taken | stocks taken | stocks lost |
|---|---|---|---|---|---|
| Behavior-cloned policy | −0.0049 | 2.71 | 2.94 | 0.0171 | 0.0197 |
| Real player's own inputs | +0.0005 | 3.07 | 3.03 | 0.0173 | 0.0173 |
| **RL agent** | **+0.0060** | **3.37** | 2.86 | 0.0170 | **0.0161** |

- **Improvement — best fighter so far:** It loses 18% fewer stocks than the behavior-cloned policy and 7% fewer than the real player, and takes stocks at the real player's rate. Its return is above the real player's, by more than `agent_v4` managed in the older world model. The dream-vs-real return correlation is 0.83. This world model drives every mode of the browser game.

**3-second dreams (`agent_v7_gru_full_ft_h180`, `--horizon 180`, 3,000 updates):** The long-window world model stays accurate long enough to train on 180-frame episodes, where KOs are about 4× more common. The replay-opponent test now builds data windows long enough for the requested horizon (60-frame results are unchanged). Results on 3-second episodes (8,192 test episodes, same world model):

| Against a real player's recorded inputs, 3 s | return | damage dealt | damage taken | stocks taken | stocks lost |
|---|---|---|---|---|---|
| Behavior-cloned policy | −0.026 | 8.77 | 9.41 | 0.056 | 0.075 |
| Real player's own inputs | −0.001 | 10.20 | 10.03 | 0.064 | 0.067 |
| RL agent, 1-second dreams (`agent_v6`) | +0.067 | 13.02 | 8.34 | 0.073 | 0.052 |
| **RL agent, 3-second dreams (`agent_v7`)** | **+0.114** | **15.48** | **8.07** | **0.089** | **0.049** |
| What really happened (replay) | 0 | 6.68 | 6.68 | 0.054 | 0.054 |

- **Improvement — it finally takes stocks:** In 3-second episodes the agent takes 39% more stocks than the real player did against the same recording (0.089 vs 0.064) and loses 27% fewer (0.049 vs 0.067). Earlier agents only learned to survive. On 1-second episodes it is close to `agent_v6` (return +0.0047 vs +0.0060).
- **Negative — trust drops with length:** Over 3 seconds the dream's return correlates 0.79 with the real outcome (0.83 at 1 s), and dream damage is inflated 53% (10.2 vs 6.7 for the same inputs). The dream's KO rate stays close to the real one (0.064 vs 0.054), and KOs dominate the return. KL from the behavior-cloned policy is higher (0.073 per frame vs about 0.03), so it plays less like a human.
- This agent now plays in the browser game.

- **Caveat:** These results are inside the dream. Real-game transfer is untested because no Melee ISO is available.

## Play Against the Dream (`src/play.py`)

A browser game: you take over player 1 from a real moment in a real replay, and the AI (RL agent or behavior-cloned policy) plays player 2. Every frame, at 60 frames per second, the server feeds both inputs to the world model and draws its prediction: stage lines, the two characters as capsules with facing, action-state labels, a shield bubble, and percent, stocks and jumps. Nothing runs the real game. The round ends at the first KO, because respawns are not modelled.

```bash
CUDA_VISIBLE_DEVICES=4 python -m src.play --world-model runs/<world model>/best.pt \
    --policy runs/policy_20k/best.pt [--agent runs/<agent>/latest.pt] --port 8765
ssh -L 8765:localhost:8765 <server>    # from your laptop, then open http://localhost:8765
```

**Modes** (buttons at the top of the page):
- **Play vs RL agent:** you control player 1.
- **Watch: RL agent vs imitation:** both sides are AI, and a new round starts after each KO.
- **Check the dream vs the real game:** both sides replay the real recorded inputs, and the real characters are drawn as dashed outlines beside the dream's prediction, with a live "units apart" readout. It needs no Melee experience to judge.

**Readability without Melee's art:** shapes encode the predicted action state. Crouches and landings squash, tumble spins, knockdowns lie flat, attacks flash a hitbox in their direction (bigger for smash attacks, a ring for neutral air), shields show a bubble sized by shield health, dodges are translucent, KO'd characters fade, and each character has a rough relative size. A gamepad works only when the page runs in your own browser (the code-server `/proxy/8765/` route), not through the remote desktop.

**Controls:** WASD to move (hold Q to tilt), J for A, K for B, Space to jump, L to shield, U to grab, arrow keys for the C-stick, R for a new round, P to pause. Browser gamepads also work. Stage geometry is approximate. The server holds a steady 60 frames per second on one GPU.

**What the AI is thinking:** Below the game, each AI-controlled character gets a panel, redrawn every frame:
- A probability cloud for where it will push the main stick and C-stick, with a ring on what it actually pressed.
- The chance of pressing each button. For the RL agent, a tick marks what the imitation policy would do in the same spot, so you can see what RL changed.
- A one-line "most likely input" summary.
- For the RL agent, its **outlook**: the value head's estimate of its score over roughly the next second (1% damage = 1 point, a stock = 100), plotted over the last 3 seconds.
- For the RL agent, how far it departs from human play right now: the per-frame KL divergence to the imitation policy, which training kept near 0.03 on average.

The imitation policy runs alongside the RL agent on the same inputs to provide this comparison.

**Separate world model for the dream-vs-real check:** `--watch-world-model` sets the model for the "check the dream" mode only. The server first used the 14K 5-second-window GRU there (10-second drift 23 vs 52); now every mode uses the fine-tuned 68K model below. Play and AI-vs-AI modes keep the 68K roll60 model the RL fighter trained in.

## Training Dashboard (`/dashboard`)

The play server also serves a dashboard at `/dashboard` (`src/dashboard.py`, `src/dashboard.html`), refreshed every 30 seconds. It reads only files the training scripts already write (`args.json`, `metrics.jsonl`, `train.log`, `eval_*.json`, pid files) and `nvidia-smi`, and shows:
- What each allowed GPU is running, with progress and a time-left estimate from the pace since the process started.
- A training-loss curve for every live run.
- A world-model leaderboard (1/10/60-frame error, uplift, move accuracy, fields beating the baseline, 10-second drift).
- The dream-vs-real drift curve.
- RL fighters' return and stocks lost over training, and the replay-opponent table.

Charts have hover tooltips, a table view, and a dark mode.

## Reproducibility

Use deterministic replay sampling and replay-name hashing for split assignment. Save checkpoints in `runs/`, retain configuration with each experiment, and never commit raw replay or training artifacts.

## Repository Workflow

Development uses feature branches, pull requests, and squash merges. Commits do not add AI co-author attribution.

## Paper Experiments

A paper draft is in `paper/` (`main.tex`; tables and figures are rebuilt from run outputs by `paper/make_assets.py`). Results now carry 95% bootstrap intervals over test replays (and training seeds where there are several, `src/stats.py`).

**Full test set (1,477 replays) with intervals:**

| Model (68K replays) | 1f | 10f | 60f | 60f vs best baseline |
|---|---|---|---|---|
| Copy last | 1.19 | 10.64 | 41.09 | |
| GRU, 1-s windows | 1.21 | 3.55 | 16.98 [16.26, 17.81] | +59% |
| Transformer, input t+1 | **0.49** | **3.47** | 17.32 [16.97, 17.68] | +58% |
| **GRU, 5-s fine-tune** | 0.85 | 3.97 | **16.39** [15.77, 17.11] | **+60%** |

- **Improvement — the fine-tune's 60-frame lead is real:** Paired by replay, it is 3.5% better than the 1-second GRU (interval 2.2–4.8%) and 5.3% better than the transformer at 60 frames.
- **Negative:** It is 12–15% worse than both at 10 frames, also outside the noise.

**Frontier LLM as a world model (`src/llm_world.py`, Nemotron 3.5 Super 120B, local):** The LLM gets the last 30 frames as text plus both players' upcoming inputs, and predicts positions, damage and action states at 1/10/60 frames. It is scored on 200 test rollouts that every model also predicts.

| Predictor (200 rollouts) | 1f | 10f | 60f | action acc 60f |
|---|---|---|---|---|
| Copy last | 1.1 | 11.6 | 40.2 | 0.05 |
| Constant velocity | 0.3 | 9.9 | 76.9 | — |
| Nemotron, no reasoning | 0.5 | 10.3 | 50.6 | 0.06 |
| Nemotron, no reasoning, 3 examples | 0.6 | 10.2 | 57.0 | 0.07 |
| Nemotron, reasoning (45% answered) | 0.8 | 9.9 | 42.9 | 0.06 |
| **GRU, 5-s fine-tune** | 0.7 | **4.1** | **14.5** | **0.71** |

- **Improvement — our model beats the frontier LLM by a wide margin:** Without reasoning, the LLM roughly ties the baselines at 10 frames and is worse than copy-last at 60 frames. Its 60-frame action accuracy is at copy-last level.
- **Negative for the LLM — reasoning does not help:** 111 of 200 reasoning answers hit the 64K-token limit with no answer (median 15 minutes per question). On the 89 it answered, it is still 15% worse than copy-last at 60 frames, and the GRU's error is 68% lower (interval 60–75%, paired).
- **Negative for the LLM — worked examples:** Three examples in the prompt made it worse at 60 frames (57.0 vs 50.6).

**Small open LLMs, zero-shot and fine-tuned (`src/llm_sft.py`):** Qwen3.5-9B and Nemotron 3.5 Lightning (30B total, 3B active) get the same prompt and the same 200 test rollouts as the 120B model. Each is then LoRA fine-tuned on 4,000 training-replay examples, where the answer is the real future.

| Predictor (200 rollouts) | 1f | 10f | 60f | action acc 60f |
|---|---|---|---|---|
| Copy last | 1.1 | 11.6 | 40.2 | 0.05 |
| Nemotron 3.5 Super 120B, zero-shot | 0.5 | 10.3 | 50.6 | 0.06 |
| Qwen3.5-9B, zero-shot | 0.3 | 12.5 | 45.6 | 0.05 |
| Nemotron 3.5 Lightning, zero-shot | 1.4 | 12.9 | 52.6 | 0.04 |
| Qwen3.5-9B, LoRA fine-tuned | **0.2** | 6.0 | 28.0 | 0.31 |
| Nemotron 3.5 Lightning, LoRA fine-tuned | **0.2** | 6.6 | 31.4 | 0.20 |
| GRU, 5-s fine-tune | 0.7 | 4.1 | 14.5 | 0.71 |

- **Negative for the LLMs — zero-shot:** Both small models, like the 120B model, are worse than copy-last at 60 frames. The GRU's 60-frame error is 68–72% lower than either.
- **Improvement for the LLMs — fine-tuning:** One epoch of LoRA (rank 16, 4,000 examples, 2.5 h for Lightning and 4.4 h for Qwen on one GPU) cuts 60-frame error by about 40% (Qwen 45.6 → 28.0, Lightning 52.6 → 31.4). Both now beat copy-last and are the best 1-frame predictors (0.2 vs 0.7 for the GRU). Every answer parses.
- **The GRU still wins:** Its 60-frame error is 48% [38, 57] lower than fine-tuned Qwen's and 54% [45, 61] lower than Lightning's. Its action accuracy is 2.3–3.5× theirs. It has about 7,000× fewer parameters and runs a whole rollout in one forward pass, where the LLMs need 4–8 s of generation per rollout.
- The fine-tuned 9B Qwen beats the 30B-A3B Lightning, so active parameters seem to matter more than total parameters here. More data is tested below.

**Qwen3.5-9B fine-tuned on 16,000 examples (`runs/llm_sft/qwen35_9b_16k`, 7.4 h on one GPU):** same recipe and test rollouts, four times the examples.

| Predictor (200 rollouts) | 1f | 10f | 60f | action acc 60f |
|---|---|---|---|---|
| Qwen3.5-9B, 4,000 examples | 0.2 | 6.0 | 28.0 | 0.31 |
| Qwen3.5-9B, 16,000 examples | 0.2 | 4.8 | 25.5 | 0.47 |
| GRU, 5-s fine-tune | 0.7 | **4.1** | **14.5** | **0.71** |

- **Improvement for the LLM — more data helps:** 60-frame error falls 9% [1, 17] and 10-frame error 20% [12, 32], paired. Action accuracy rises from 0.31 to 0.47.
- **The GRU still wins:** Its 60-frame error is 43% [31, 53] lower (was 48%) and its action accuracy 1.5× higher.
- **Negative — slow scaling:** Four times the data bought 9% at 60 frames. Closing the gap this way would cost far more compute than the GRU's 19 GPU-hours.

**Seed study (14K replays, 3 seeds each, 1,477-replay test; 60-frame position error, 10-second median gap):**

| Configuration | 60f | Action acc 60f | 10-s gap |
|---|---|---|---|
| GRU, teacher forcing only | 55.9 | 0.106 | 923 |
| GRU, 1-s rollouts | 19.6 | 0.657 | 73 |
| GRU, 1-s, weight 3, input t+1 | 19.4 | 0.682 | 74 |
| GRU, 5-s rollouts, weight 3, input t+1 | 21.0 | 0.661 | **24** |
| Transformer, 1-s rollouts | **18.8** | 0.632 | 77 |
| MLP (4 frames), 1-s rollouts | 20.5 | 0.592 | 76 |
| RSSM, teacher forcing | 89.6 | 0.075 | 1195 |
| RSSM, 1-s rollouts | 38.0 [19.0, 74.1] | 0.458 | 354 |

- **Improvement — rollouts are robust across seeds:** Rollout training cuts 60-frame error by 65% vs teacher forcing, and the 10-second gap by 13×.
- **With rollouts, architecture matters little:** The transformer, GRU and MLP are within 9% at 60 frames. At 14K replays, the transformer is slightly best.
- **Negative — RSSM is unstable:** One of three RSSM rollout seeds diverged (74.7 vs 19.5 and 19.9).
- **5-s windows are stable across seeds:** The 10-second gap falls 3.1×, at the cost of 46% higher 10-frame error.
- **68K drift, with intervals:** The 5-s fine-tune cuts the median 10-second gap from 54.7 to 27.8.

**RL agents, 3 seeds pooled (8,192 replay-opponent episodes per row):**
- **Improvement — 3-s episodes:** The agent trained in 3-s dreams takes 39% more stocks than the human (0.089 vs 0.064) and loses 27% fewer (0.049 vs 0.067).
- **Improvement — 1-s episodes:** It loses 25% fewer stocks than BC and 12% fewer than the human.
- **Caveat:** The result holds across seeds, but only inside the dream.

**Nemotron 3.5 Super as a player (`src/llm_player.py`, 512 3-second episodes, a menu of 30 moves every 10 frames):**

| Our side | Return | Stocks taken | Stocks lost |
|---|---|---|---|
| Random menu moves | -0.200 | 0.027 | 0.201 |
| Nemotron, no reasoning | -0.117 | 0.027 | 0.146 |
| Behavior cloning | -0.037 | 0.049 | 0.074 |
| RL, 3-s dreams | **+0.092** | **0.066** | **0.043** |

- **Negative for the LLM:** It beats random moves (+0.083 [0.045, 0.120] paired) but loses to BC (-0.080 [-0.118, -0.044]). It loses twice as many stocks, mostly by drifting off stage: 41% of its moves go right and 11% left.
- **Reasoning mode, first attempt failed:** It took a median 47 s per decision at 16 requests at once, and the shared inference server went down mid-run.
- **Reasoning mode, rerun (`runs/llm_player/nemotron_think.json`, 64 test episodes, 4 requests at once, 2.9 h):**

  | Player (same 64 episodes) | Return | Stocks taken | Stocks lost |
  |---|---|---|---|
  | Random moves | -0.179 | 0.016 | 0.172 |
  | Nemotron, reasoning | -0.050 [-0.136, 0.034] | 0.031 | 0.078 |
  | Behavior cloning | +0.044 | 0.062 | 0.031 |
  | RL, 3-s dreams | **+0.109** | 0.031 | **0.016** |

  - **Improvement for the LLM:** Reasoning beats random moves by +0.129 [0.018, 0.247], paired. The left–right bias is gone (31% right, 27% left).
  - **Negative for the LLM:** Still below the RL agent (-0.159 [-0.236, -0.094]). Below BC by -0.093 [-0.203, 0.004], which does not exclude zero.
  - **Cost:** median 27 s and 3,300 tokens per decision; 34 of 1,095 answers hit the 16,000-token limit and 33 moves fell back to waiting. About 160× too slow for real-time play.
  - **Caveat:** 64 episodes, so intervals are wide. Not the same episodes as the 512-episode table, so compare within this table only.
- **New option — `--replay <responses.jsonl>`:** Recomputes results from logged moves without calling the LLM. The dream is deterministic, so it reproduces the games exactly.

**Qwen3.5-9B trained as a player with RL in the dream (`src/llm_player_rl.py`):** Same menu, prompt and 512 test episodes as the Nemotron player. Each update plays 16 training starts 4 times with sampled answers. Every answer gets its episode's return minus its group's mean (a GRPO-style baseline). LoRA rank 16, lr 2e-5, about 75 s per update on one GPU.

| Qwen3.5-9B player (512 test episodes) | Return | Stocks taken | Stocks lost |
|---|---|---|---|
| Zero-shot | -0.299 | 0.047 | 0.354 |
| After 20 RL updates (~25 min) | **-0.080** | 0.049 | 0.148 |
| After 40 RL updates | -0.093 | 0.033 | 0.125 |
| After 80 RL updates (final, 2 h) | -0.085 | 0.031 | 0.113 |

- **Improvement — RL works on the LLM:** Zero-shot, Qwen is worse than random moves. After 20 updates it beats random moves by +0.119 [0.080, 0.157] and the 120B Nemotron by +0.036 [0.003, 0.070], paired.
- **Most of the gain is survival:** Stocks lost per episode fall from 0.35 to 0.15. Stocks taken do not rise.
- **Negative — still below non-LLM players:** It trails BC (-0.043 [-0.083, -0.006]) and both RL agents. Updates 20 to 80 brought no further test gain. The final player still beats Nemotron by +0.032 [0.002, 0.063] and trails BC by -0.048 [-0.079, -0.018].
- **Problem — learning signal dries up:** The policy became nearly deterministic. Answers from groups whose 4 episodes all had the same return get zero advantage. Their share rose from about a quarter to three-quarters by the final update. Next: sample at a higher temperature, use more samples per start, or add a per-decision reward.

**Against slippi-ai (Phillip), `src/eval_slippi_ai.py`:** slippi-ai's released ONNX models (general RL models for 18 characters, at rating tiers bronze to super-gm) play our side in the same 512-episode replay-opponent test, inside our world model.
- **How it runs:** A bridge (`src/slippi_ai_server.py`, in its own env `.venv_slippi_ai` with `third_party/slippi-ai`) gives them our dreamed state in their observation format. Their own delay queue, observation filter and controller decoder are used. Missing: invulnerability and items. 508 of the 512 episodes use a character they play.
- **New options:** `--slow-down N` (in `src/eval_agent.py` and `src/eval_slippi_ai.py`) applies our policies' decisions N frames late. `src/train_policy.py --delay D` trains a policy that predicts the input D frames ahead. `src/imagine.py` handles both with a decision queue, and reproduces the old results exactly when there is no delay.

| Our side | Delay | Return | Stocks taken | Stocks lost |
|---|---|---|---|---|
| BC | 0 | -0.037 | 0.049 | 0.074 |
| RL, 3-s dreams | 0 | **+0.092** | 0.066 | 0.043 |
| slippi-ai super-gm | 21 | -0.001 | 0.047 | 0.053 |
| slippi-ai master | 21 | +0.026 | 0.061 | 0.043 |
| slippi-ai diamond / gold / bronze | 21 | +0.019 / -0.020 / -0.033 | | |
| BC, slowed by 21 | 21 | -0.109 | 0.037 | 0.111 |
| RL, 1-s dreams, slowed by 21 | 21 | -0.057 | 0.045 | 0.096 |
| RL, 3-s dreams, slowed by 21 | 21 | -0.012 | 0.041 | 0.078 |
| slippi-ai master, first 21 frames committed* | 21 | +0.006 | 0.049 | 0.047 |
| slippi-ai super-gm, first 21 frames committed* | 21 | -0.008 | 0.051 | 0.061 |

\* The first 21 dreamed frames use the human's already committed inputs, exactly as for our delayed agents.

- **Undelayed, our RL agent beats every slippi-ai tier:** by 0.067–0.126 return, all intervals above zero. Every tier beats or ties our BC policy.
- **Two advantages for us:** Our agents were trained in this world model, and they react on the next frame. slippi-ai reacts 21 frames late.
- **Equal delay — a tie:** Slowed to slippi-ai's delay without retraining, our best agent ties master (+0.018 [-0.015, 0.053] in their favour) and super-gm (+0.004 [-0.028, 0.037]).
- **Negative — delay costs our agents about 0.1 return:** Our BC policy, never trained to act ahead, falls well below slippi-ai.

**Delay-trained policies and a bigger BC (68K replays, 4 epochs each; same 512 test episodes):**

| Our side | Delay | Return | Stocks taken | Stocks lost |
|---|---|---|---|---|
| BC, slowed by 21 (from above) | 21 | -0.109 | 0.037 | 0.111 |
| BC, delay-trained (`policy_full_d22`) | 21 | -0.042 | 0.041 | 0.068 |
| BC, delay-trained, bigger (`policy_full_h512l3_d22`) | 21 | -0.037 | 0.041 | 0.064 |
| RL, 3-s dreams, slowed by 21 (from above) | 21 | -0.012 | 0.041 | 0.078 |
| **RL, 3-s dreams, delay-trained (`agent_v8_d22_h180`)** | 21 | **+0.030** | 0.062 | 0.062 |
| BC, bigger, no delay (`policy_full_h512l3`) | 0 | -0.032 | 0.035 | 0.064 |

| BC policy (test set, 1,477 replays) | Loss | Exact input, all frames | Exact input, changed frames |
|---|---|---|---|
| Hidden 256, 2 layers, 8 epochs (old) | 0.454 | 0.785 | 0.271 |
| Hidden 512, 3 layers, 4 epochs | **0.436** | **0.789** | **0.285** |
| Hidden 256, delay 22 | 0.474 | 0.782 | 0.262 |
| Hidden 512, 3 layers, delay 22 | 0.448 | 0.787 | 0.279 |

- **Improvement — training with the delay recovers most of its cost:** Delay-trained BC scores -0.042 at delay 21. The slowed-down BC scores -0.109 and the undelayed BC -0.037.
- **Improvement — fair comparison with slippi-ai:** The delay-trained RL agent scores +0.030. Paired, it is +0.038 [0.004, 0.073] above super-gm, +0.024 [-0.006, 0.054] above master, and +0.042 [0.009, 0.077] above our slowed-down agent.
- **Caveat:** Our agent still has the home advantage: it was trained in this world model. One seed.
- **Improvement — bigger BC imitates better:** Changed-frame accuracy rises from 0.271 to 0.285, and loss falls from 0.454 to 0.436, in half the epochs.
- **Negative — bigger BC does not play better in the dream:** Its return is +0.005 [-0.026, 0.036] above the old BC, and +0.004 [-0.026, 0.036] with delay. RL on top of the bigger BC is untested.

**Bigger test, stronger agents, neutral ground (all at delay 21, first 21 frames committed):** `logs/opt/strong_eval.sh`, results in `runs/slippi_ai/fair_4096.json` and `runs/slippi_ai/neutral_tf.json`.
- **Bigger test:** 4,096 episodes in our GRU world model (4,019 with a character slippi-ai plays).
- **Neutral ground:** 2,048 episodes (2,014 for slippi-ai) in the transformer world model `tf_full_kin_roll60_mask_stable_next`, which no agent trained in. `--no-reference` skips pairing with the 512-episode file.
- **Stronger agents:** two more seeds of `agent_v8_d22_h180` (`_s8`, `_s9`), an 8,000-iteration run (`_long`), and RL from the bigger delay-trained BC (`agent_v9_big_d22_h180`, 3,000 iterations).

| Player (delay 21) | Own world model, 4,019 episodes | Neutral world model, 2,014 episodes |
|---|---|---|
| BC, delay-trained | -0.032 [-0.044, -0.021] | +0.032 [0.016, 0.047] |
| RL, delay-trained, seed 7 | +0.034 [0.021, 0.046] | +0.071 [0.056, 0.085] |
| RL, delay-trained, seed 8 | +0.041 [0.028, 0.054] | +0.069 [0.054, 0.083] |
| RL, delay-trained, seed 9 | +0.034 [0.021, 0.047] | +0.066 [0.052, 0.081] |
| RL, delay-trained, 8,000 iterations | +0.070 [0.057, 0.082] | **+0.091** [0.076, 0.106] |
| RL, delay-trained, from bigger BC | **+0.073** [0.060, 0.085] | +0.090 [0.076, 0.105] |
| slippi-ai master | +0.013 [0.001, 0.025] | +0.075 [0.061, 0.090] |
| slippi-ai super-gm | +0.006 [-0.006, 0.018] | +0.057 [0.042, 0.072] |

| Paired difference in return (ours minus slippi-ai) | Own, vs master | Own, vs super-gm | Neutral, vs master | Neutral, vs super-gm |
|---|---|---|---|---|
| 3 seeds, 3,000 iterations (mean) | +0.023 [0.013, 0.033] | +0.030 [0.020, 0.041] | -0.007 [-0.017, 0.004] | +0.012 [0.001, 0.022] |
| 8,000 iterations | +0.056 [0.045, 0.067] | +0.063 [0.052, 0.075] | +0.016 [0.003, 0.028] | +0.034 [0.021, 0.046] |
| From bigger BC | +0.059 [0.048, 0.070] | +0.066 [0.055, 0.078] | +0.015 [0.004, 0.026] | +0.033 [0.021, 0.045] |

- **Improvement — ahead of slippi-ai on neutral ground:** Both stronger agents beat master and super-gm in a world model they never trained in, at equal delay. Intervals are above zero.
- **Negative — the base recipe only ties master there:** Its lead in our own world model (+0.023) was home advantage; on neutral ground it is -0.007 [-0.017, 0.004].
- **Improvement — longer RL helps:** 8,000 iterations beat 3,000 by 0.036 [0.026, 0.046] at home and 0.020 [0.010, 0.030] on neutral ground.
- **Improvement — bigger BC helps RL:** RL from the bigger BC reaches in 3,000 iterations what the small one needs 8,000 for (+0.039 [0.029, 0.050] over seed 7 at home). Undelayed, the same swap (`agent_v9_big_h180`, +0.102) is not significantly better than v7 (+0.010 [-0.021, 0.040], 512 episodes).
- **Caveats:**
  - Margins over master are small, about 1.5 damage points per 3-second episode.
  - Each stronger agent is one seed.
  - Both world models learned from the same replays. slippi-ai trained in the real game and sees here a state without invulnerability or items.
  - This does not show our agent would beat slippi-ai in the real game.

**Combined recipe, three seeds (`agent_v10_big_d22_h180_8k_s7/8/9`, `logs/opt/rl_big_long.sh`):** RL from the bigger delay-trained BC for 8,000 iterations, about 3 hours each.

| Player (delay 21) | Own world model, 4,019 episodes | Neutral world model, 2,014 episodes |
|---|---|---|
| Combined, seed 7 | +0.096 [0.083, 0.109] | +0.103 [0.089, 0.118] |
| Combined, seed 8 | **+0.102** [0.089, 0.114] | +0.104 [0.089, 0.118] |
| Combined, seed 9 | +0.099 [0.086, 0.112] | **+0.111** [0.096, 0.125] |
| slippi-ai master | +0.013 | +0.075 |
| slippi-ai super-gm | +0.006 | +0.057 |

| Paired difference (mean of 3 seeds minus other) | Own world model | Neutral world model |
|---|---|---|
| vs slippi-ai master | +0.086 [0.076, 0.096] | +0.031 [0.021, 0.041] |
| vs slippi-ai super-gm | +0.093 [0.083, 0.103] | +0.049 [0.038, 0.060] |
| vs bigger BC, 3,000 iterations | +0.026 [0.018, 0.035] | +0.016 [0.008, 0.024] |
| vs small BC, 8,000 iterations | +0.029 [0.020, 0.038] | +0.015 [0.005, 0.026] |

- **Improvement — clear win over slippi-ai at equal delay:** Every seed beats master and super-gm in both world models, all intervals above zero. On neutral ground the lead over master doubled, from 0.015 to 0.031.
- **Improvement — the two changes add up:** The combined recipe beats each change alone in both world models.
- **Caveat, unchanged:** All of this is inside learned world models; no real-game test.

**Negative — RL inside the bigger world model does not play better (`agent_v11_wm512_big_d22_h180_8k_s7/8/9`, `logs/opt/rl_wm512.sh`):** same combined recipe, dreamed in the hidden-512 GRU.

| Trained in | Neutral transformer, 2,014 episodes | GRU 256, 4,019 episodes |
|---|---|---|
| GRU 256 (3 seeds) | +0.103 / +0.104 / +0.111 | +0.096 / +0.102 / +0.099 (home) |
| GRU 512 (3 seeds) | +0.105 / +0.100 / +0.100 | +0.087 / +0.086 / +0.094 |
| Paired, 512 minus 256 (seed means) | -0.004 [-0.010, 0.002] | -0.010 [-0.017, -0.004] |

- **Neutral ground:** a tie. The 22% better simulator did not make a better player.
- **In GRU 256:** slightly lower, as expected, since the other agents trained there.
- **Improvement — the slippi-ai win is robust:** These agents never trained in either test world model and still beat master by +0.027 [0.016, 0.037] (transformer) and +0.075 [0.065, 0.085] (GRU 256).

