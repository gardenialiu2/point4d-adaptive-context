# Learned scheduler experiment

Part A runs frozen Point4D. Part B scores runs and owns the decision rules. This document is the next experiment, after those two parts have a real 48-versus-64 comparison. It does not replace that comparison. Point4D stays frozen. Overlap stays at eight frames. The only action is 48 or 64.

No measured scheduler result exists yet. The numbers in `fixtures/part_b/` are a constructed math check.

## What has to finish first

Training starts only after all four of these exist:

1. Part A has run the same clips at fixed 48 and fixed 64 and recorded runtime and peak memory.
2. Part A has saved pairs from the same incoming state, continued both branches to the same endpoint, and exported them in the paired-record format.
3. Part B has scored those pairs. `benefit = error_48 - error_64` is positive when 64 is more accurate. Cost stays in its own fields.
4. The benefits are not all the same. Some boundaries should favor 48, some 64, or the confidence features should separate those cases on a validation split. If every boundary prefers the same length, stop and report that. There is nothing for a scheduler to learn.

Ground truth is used to build labels and to score held-out video. It is never a model input.

## Two parallel parts

| Part | Owns | Does not touch |
| --- | --- | --- |
| A: Rollout runner | Collecting training pairs, running a saved policy on held-out video, cost ledgers | Training, plots, label math |
| B: Scheduler | Evidence check, training table, small model, comparison to the rules already in `policies.py`, figures | Point4D launches, state snapshots |

Both use the records in `src/adaptive_point4d/contracts.py`. A learned policy returns the same decision object as `fixed_48` and `confidence_direct`: either 48 or 64 before a run, or accept or extend after a 48-frame pass. Direct mode and extend mode are trained separately because they see different features.

## Part A, in order

1. On the train manifests, at the agreed boundaries, save the incoming state and run 48 and 64 independently. Continue both with fixed 48 to the scoring endpoint. Write one paired record per boundary. Count every Point4D call, including a discarded 48-frame pass.
2. Add `scripts/collect_pairs.py` so a manifest plus a boundary list produces those paired records.
3. Add `scripts/run_policy.py` so a policy name, including a later `learned_direct` or `learned_extend`, runs a whole held-out video. The script calls `decide` and does not read ground truth.
4. Run the frozen comparison policies on the held-out manifests after Part B freezes the validation threshold and the saved model: `fixed_48`, `fixed_64`, `random_direct`, `random_extend`, `confidence_direct`, `confidence_extend`, and the learned policies. Use the same point set and the same videos.
5. Return chunk results, the actual window list, and the full cost ledger.

Files: `scripts/collect_pairs.py`, `scripts/run_policy.py`, and the runner code under `src/adaptive_point4d/backbone.py`, `handoff.py`, and `runner.py`.

## Part B, in order

1. Score the paired records with `scripts/build_labels.py`. Check the evidence gate above before any training run is treated as a result.
2. Build a training table. Each row is a feature record from `features.py` plus `error_48`, `error_64`, `benefit`, and the cost fields. Direct rows use `previous_accepted` features. Extend rows use `standard_pass` features. Keep the two tables separate.
3. Fit a small regressor or MLP that predicts benefit from those features. Fit preprocessing on train rows only. Choose the confidence threshold and the cost penalty on validation scenes. The held-out scenes stay untouched until the model and the penalty are frozen.
4. Add `scripts/train_controller.py`. It reads label files and writes a policy config that `decide` can load. It must refuse to train when the evidence gate fails.
5. Add `scripts/plot_results.py`. Plot accuracy against runtime, and against FLOPs when Part A could measure them. Peak memory is a separate column. Mark hindsight selection as a diagnostic, not as a method.
6. Score the held-out rollouts Part A returns. Compare the learned policies with the fixed lengths, the random choices, and the confidence rules at similar total compute.

Files: `scripts/train_controller.py`, `scripts/plot_results.py`, and a learned-policy loader next to `src/adaptive_point4d/policies.py`.

## What each agent can start before the other finishes

Part B can write the trainer and the plot script against `fixtures/part_b/label_reappearance.json` and keep the output marked `measured: false`. That fixture always prefers 64, so it checks that the code runs. It is not a training result.

Part A can write pair collection and policy execution against `fixtures/part_b/sequence_manifest.json` before a learned model exists. The first real pairs are what Part B trains on.

## Held-out comparison

Report, for the same videos and the same points:

- fixed 48 and fixed 64
- random direct and random extend
- confidence direct and confidence extend
- learned direct and learned extend, only if the evidence gate passed
- hindsight choice, labeled as a diagnostic

Metrics stay the ones already implemented: 3D error, percent of points within 0.1, 0.3, 0.5, and 1.0 meters, survival, and error on the eight frames after a point becomes visible again. Also report runtime, peak memory, number of Point4D calls, and FLOPs when available. A longer chunk that costs more and is not more accurate does not count as an improvement.

## Still deferred

Adaptive overlap, a separate schedule for every point, backward repair, and any update of Point4D's weights stay out of this experiment.
