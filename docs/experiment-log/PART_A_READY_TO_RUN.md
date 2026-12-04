# Part A execution handoff

Updated November 22, 2026. This is an engineering runbook, not a completed held-out experiment or a student report. The existing two-scene development results are preserved. All work in this update is CPU preparation; no paid instance was created.

## What is implemented

- Corrected annotation registration, then an actual RGB-loader bridge with query/frame/pixel identities, source hashes and calibration checks.
- A frozen train/validation/test declaration validator, excluding both pilot families from every new-study split. Scene families and object/query selection still need a human-reviewed data declaration; software cannot establish semantic scene independence from names alone.
- An expanded bounded policy correctness harness: fixed32/48/64, scripted accept/extend/shorten, and seeded three-way direct/inspect-and-retry random paths. Numerical tolerances remain `atol=1e-4, rtol=1e-3`. Independent accepted-schedule replay bypasses the policy runner; every discarded pass remains charged. Legacy default behavior remains supported.
- Explicit measurement protocol, separate same-policy warmups, three measured repeats, actual source/callback/hardware/input provenance and a run-artifact auditor feeding the runtime-budget selector. The auditor reads the actual saved files, recomputes the existing Part B score and rejects incompatible records.
- A CPU planner that writes exact gate/run/score/audit/selection command arguments and a run index, without executing them. It validates all validation inputs before publication and predeclares the measurement order.
- Saved 3D-track, raw-confidence and attempted-window diagnostics. Representative [robot](../../results/tracking-inspection/r4/tracks-and-schedule.png) and [person](../../results/tracking-inspection/d78/tracks-and-schedule.png) figures use the original fixed48 predictions. They have no RGB or ground truth, apply no scale/alignment and make no accuracy claim.

## Inputs still needed from Part B / joint review

1. New independent scene-family assignments for all train/validation/test splits, declared frames and point/object selection, source dataset revision/download receipt and condition definitions. Both existing pilot families stay development-only.
2. Runnable candidate policy definitions/settings. The supplied batch blueprint contains fixed32/48/64 and seeded three-way random direct/inspect-and-retry. A three-way confidence implementation/configuration still needs to be supplied. A learned model remains optional and unjustified by the current six constant labels.
3. Scoring-protocol review and a decision to collect the declared batch. Validation selects settings; only then are they frozen for test. No test-score-based tuning is allowed.

New GPU pricing, storage needs and the session cap must be shown and approved before starting a paid instance. This runbook and generated command files do not grant that approval. Final expanded policy checks and the representative real-data importer check have not yet run on a GPU host.

## Remote preparation

Keep real annotations/images and weights on the remote data/GPU host. Restore the pinned project environment in a separate checkout, verify the real GPU/VRAM/storage there, and record dataset retrieval provenance. The old `restore_thunder.sh` is a historical two-way pilot restoration script; it does not download the new independent study or declare its splits.

For every agreed scene, register annotations with the declared split and explicit `--lengths 32 48 64` as described in [POINTODYSSEY_IMPORT.md](POINTODYSSEY_IMPORT.md). Then bridge its RGB input:

```sh
python3 scripts/prepare_pointodyssey_inputs.py prepare \
  --imported-dir /remote/prepared/SCENE/imported \
  --rgb-dir /remote/data/SCENE/rgbs --annotation /remote/data/SCENE/anno.npz \
  --out /remote/prepared/SCENE/inputs
```

Use real declared paths in place of these illustrative names. Ordinary preparation fails on unknown calibration, changed annotations, mismatched point/frame identities or bad RGB ordering/dimensions. `--diagnostic-only` can inspect an unsupported input but cannot enter the new study. The importer selects a motion group; it does not prove one object. Object-specific collection still needs its declared grouping.

Freeze all prepared splits together, without entering hashes by hand:

```sh
python3 scripts/freeze_study.py \
  --prepared-inputs /remote/prepared/TRAIN/inputs /remote/prepared/VAL/inputs /remote/prepared/TEST/inputs \
  --output /remote/prepared/study.json
```

The freezer preserves existing split assignments, computes actual artifact hashes and rejects family overlap, pilot reuse, diagnostic inputs and incomplete split declarations. It fingerprints test GT bytes without scoring test predictions.

## Prepare the validation batch, without execution

Review candidate definitions with Vivian before collection. [policy_batch_candidates.json](../../configs/policy_batch_candidates.json) is a baseline/random blueprint, not a frozen confidence policy. [policy_measurement_protocol.json](../../configs/policy_measurement_protocol.json) declares one warmup and three repetitions with matched seeds. The [cost protocol](COST_OBJECTIVE.md) defines runtime/quality aggregation and the predeclared budgets.

```sh
python3 scripts/prepare_policy_batch.py \
  --study /remote/prepared/study.json \
  --protocol configs/policy_measurement_protocol.json \
  --candidates configs/policy_batch_candidates.json \
  --output outputs/NEXT/prepared --runs-root outputs/NEXT/results
```

This writes `commands.json`, `validation-plan.json`, `runs-index.json`, immutable configuration files and 120-frame prefix gate inputs. It decodes actual validation RGBs and checks bridge hashes. The current bounded gate requires at least120frames and at most32queries per clip, with contiguous source frames and v0.2 manifests. All generated jobs address validation scenes; train/test are not inferred or scored by this planner. With V validation clips and C configurations, it declares V×C×3 measurements plus one same-policy warmup per measurement. One real correctness gate is required per validation clip before collecting measurements. The output receipt gives exact counts; it is not a cost estimate or session authorization.

Commit/push the final source before actual measurements and keep data/plans/results in ignored storage. Comparable runs require a clean source revision and actual CUDA device UUID. Do not relax this check by labelling dirty or CPU runs as measured GPU records.

## Approved execution, audit and backup

After a separate compute approval, run the generated gate commands first and stop on any failure. All gates must report real GPU verification; CPU control-flow tests do not satisfy this requirement. Execute each declared run/score job in the saved order, retaining stdout/stderr, warmup folders, pass journals, errors, tracks and manifests. Do not silently replace failed measurements or drop videos. Stop starting new jobs before the approved cap, reserving time for backup and shutdown. If a session ends early, preserve the partial index/results; the auditor rejects an incomplete repetition grid.

The run CLI records effective configuration, source and input signatures, warmup costs, actual hardware/checkpoint identity, all attempted passes and measured timing scope. The adapter command in `commands.json` checks the complete actual run/score grid and produces canonical records plus an audit receipt. The subsequent selector command chooses validation configurations at 1.0×, 1.25× and 1.5× fixed48. Model loading/warmup/final export stay outside the common measured scope. An OOM or failed measurement makes its configuration infeasible; a failed reference is fatal. Invalid inputs/provenance are errors, not candidates to omit.

Before deleting an approved instance, archive complete/failed run outputs and journals, environment/source/checkpoint/dataset identities, frozen plans/manifests, prepared annotation/query identities, scores, audit/selection receipts and checksum manifests. Keep source data/weights off the laptop/GitHub; save their pinned retrieval instructions/hashes. Verify the uploaded archive and Git commit before deleting only the approved instance. Repo preparation tools do not create or delete Thunder instances; that is a separate authorized setup/shutdown step.

For a saved run with `run.json`, `tracks.npz` and `chunk_result.json`:

```sh
python3 scripts/visualize_tracks.py --run outputs/NEXT/results/COMPLETED_RUN --output outputs/NEXT/figures/COMPLETED_RUN
```

Install the optional `plots` dependencies if needed. The tool verifies identities and schedules before creating new PNG/PDF outputs; it retains rejected passes. These are track/schedule diagnostics, not RGB overlays or scored held-out results. Actual test rollouts and the student-written scientific interpretation remain subsequent work after validation-frozen policies and compute approval.
