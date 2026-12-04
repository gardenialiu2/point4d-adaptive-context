# Learned scheduler experiment

The accuracy-only gate failed on November 20, 2026. Both development clips and all six same-state triples prefer 64. The current split is [SCHEDULER_NEXT.md](SCHEDULER_NEXT.md). This file keeps the earlier 32, 48, and 64 menu.

Part A runs frozen Point4D. Part B scores runs and owns the decision rules. This document is the next experiment, after a real comparison of chunk length. Point4D stays frozen. Overlap stays at eight frames.

The learned scheduler predicts one of three lengths: 32, 48, or 64. It does not predict an arbitrary length. These are the justified menu: 48 is Point4D's published long-video chunk size, 64 is the longest sequence length in its training and single-chunk evaluation, and 32 is a shorter length included in its runtime measurements. All three lie inside the 16-to-64-frame range used in Point4D training.

The current scorer and fixture compare 48 and 64 only. This experiment extends that action set to include 32. No measured scheduler result exists yet. The numbers in `fixtures/part_b/` are a constructed math check.

## What has to finish first

Training starts only after all four of these exist:

1. Part A has run the same clips at fixed 32, fixed 48, and fixed 64, and recorded runtime and peak memory for each.
2. Part A has saved triples from the same incoming state, continued every branch to the same endpoint, and exported them with matching frame and query ids.
3. Part B has scored those triples. The label stores `error_32`, `error_48`, and `error_64`. The hindsight choice is the length with the lowest error. Cost stays in its own fields.
4. The best length is not the same at every boundary. Some boundaries should favor different lengths, or the confidence features should separate those cases on a validation split. If every boundary prefers the same length, stop and report that. There is nothing for a scheduler to learn.

Ground truth is used to build labels and to score held-out video. It is never a model input.

## Two parallel parts

| Part | Owns | Does not touch |
| --- | --- | --- |
| A: Rollout runner | Collecting the three-way runs, running a saved policy on held-out video, cost ledgers | Training, plots, label math |
| B: Scheduler | Evidence check, training table, small model, comparison to fixed and confidence rules, figures | Point4D launches, state snapshots |

Both use the records in `src/adaptive_point4d/contracts.py`. A learned policy returns one of 32, 48, or 64. Two timings are trained separately because they see different features:

- **Direct.** Before the run, choose 32, 48, or 64 from the previously accepted chunk.
- **Extend.** Run the published 48-frame chunk first. After seeing that pass, accept it or rerun 32 or 64 from the same saved state. A discarded 48-frame pass stays in the cost.

## Part A, in order

1. On the train manifests, at the agreed boundaries, save the incoming state and run 32, 48, and 64 independently. Continue each branch with fixed 48 to the scoring endpoint. Write one record per boundary with all three branches. Count every Point4D call, including a discarded pass.
2. Add `scripts/collect_pairs.py` so a manifest plus a boundary list produces those records. The name can stay; the record holds three branches.
3. Add `scripts/run_policy.py` so a policy name, including a later `learned_direct` or `learned_extend`, runs a whole held-out video. The script calls `decide` and does not read ground truth. Legal actions are 32, 48, and 64.
4. Run the comparison policies on the held-out manifests after Part B freezes the validation threshold and the saved model: fixed 32, fixed 48, fixed 64, a random choice among the three, the confidence rules, and the learned policies. Use the same point set and the same videos.
5. Return chunk results, the actual window list, and the full cost ledger.

Files: `scripts/collect_pairs.py`, `scripts/run_policy.py`, and the runner code under `src/adaptive_point4d/backbone.py`, `handoff.py`, and `runner.py`.

## Part B, in order

1. Score the three branches on the same frames and the same points. Check the evidence gate above before any training run is treated as a result.
2. Build a training table. Each row is a feature record from `features.py` plus `error_32`, `error_48`, `error_64`, the hindsight length, and the cost fields. Direct rows use `previous_accepted` features. Extend rows use `standard_pass` features. Keep the two tables separate.
3. Fit a small regressor or MLP that scores the three candidate lengths from those features and picks one. Fit preprocessing on train rows only. Choose the confidence threshold and the cost penalty on validation scenes. The held-out scenes stay untouched until the model and the penalty are frozen.
4. Add `scripts/train_controller.py`. It reads label files and writes a policy config that `decide` can load. The saved policy outputs only 32, 48, or 64. It must refuse to train when the evidence gate fails.
5. Add `scripts/plot_results.py`. Plot accuracy against runtime, and against FLOPs when Part A could measure them. Peak memory is a separate column. Mark hindsight selection as a diagnostic, not as a method.
6. Score the held-out rollouts Part A returns. Compare the learned policies with the three fixed lengths, the random choices, and the confidence rules at similar total compute.

Files: `scripts/train_controller.py`, `scripts/plot_results.py`, and a learned-policy loader next to `src/adaptive_point4d/policies.py`.

## What each agent can start before the other finishes

Part B can write the trainer and the plot script against `fixtures/part_b/label_reappearance.json` and keep the output marked `measured: false`. That fixture has no 32-frame branch and always prefers 64, so it only checks that the code runs. It is not a training result.

Part A can write collection and policy execution against `fixtures/part_b/sequence_manifest.json` before a learned model exists. The first real 32, 48, and 64 runs are what Part B trains on.

## Held-out comparison

Report, for the same videos and the same points:

- fixed 32, fixed 48, and fixed 64
- a random choice among those three, for each decision timing
- confidence rules that also choose among those three
- learned direct and learned extend, only if the evidence gate passed
- hindsight choice among the three, labeled as a diagnostic

Metrics stay the ones already implemented: 3D error, percent of points within 0.1, 0.3, 0.5, and 1.0 meters, survival, and error on the eight frames after a point becomes visible again. Also report runtime, peak memory, number of Point4D calls, and FLOPs when available. A longer chunk that costs more and is not more accurate does not count as an improvement.

## Still deferred

Predicting a length other than 32, 48, or 64, adaptive overlap, a separate schedule for every point, backward repair, and any update of Point4D's weights stay out of this experiment.
