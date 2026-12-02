# Annotated pilot and next execution checks

## Completed GPU experiment

Two independent fixed-policy Point4D runs used the first 200 frames of PointOdyssey sample `r4_new_f`, 32 initial visible/valid points on the same eroded moving-robot segmentation region (BGR 38,217,66), resolution 294x518, overlap eight, seed zero, and one full warmup per setting. Query sampling used initialization pixels only. All 32 points move more than 5 cm in world coordinates; future errors were not used to choose them.

- Fixed48: mean 3D error 1.077912 m, post-reappearance error 0.645795 m, tracking 24.192857 s, peak allocated 23.494433 GiB.
- Fixed64: mean 3D error 0.562301 m, post-reappearance error 0.365563 m, tracking 24.790236 s, peak allocated 29.507093 GiB.
- Both produced finite `(200,32,3)` trajectories and `(200,32)` confidence, correct IDs, identical input/query hashes, and all 6,400 valid observations with zero missing predictions.
- On this clip only, 64 reduced mean error by 47.83%, took about 2.47% more measured tracking time, and used more memory. One measured repeat is not a timing uncertainty estimate.

This is a development pilot, not a held-out benchmark, matched-FLOP comparison, or an adaptive-policy result. It does not prove that extending at any particular boundary helps: the two complete fixed schedules have different predicted histories. Same-state paired collection remains a separate next experiment.

## Data, coordinates, and scorer

Public source: https://huggingface.co/datasets/aharley/pointodyssey at revision `4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb`, sample.tar.gz. Exact point indices, annotation hash, camera transform, checkpoint hash, and hardware are in `results/r4-pilot/pointodyssey-r4-200-pilot.json`. The official sample split and pretrained-model exposure are not established; all related scene variants must stay in the local development/train split until a proper held-out protocol is established.

The original dataset stores world-space trajectories. Preparation transforms them once using the first selected frame's world-to-camera extrinsic. Independent projection onto dataset 2D labels gave median 0.204 px and p95 0.440 px for the selected queries. The Part B scorer then estimates one global median norm-ratio scale per complete result on the same frame/query set. No per-window fitting or camera-pose oracle is used during inference.

Scorer caveat: the existing `n_reappearance_events` field counts expanded 8-frame post-event scoring entries (1,600), not unique visibility transitions (200). Original Part B scoring code and outputs were preserved. Use the separately recorded actual transition count when describing events. Absolute scores are preliminary until the students review the coordinate/scale/validity protocol against their intended benchmark.

## Artifacts and preservation

Execution source commit: `521bb20`; upstream remains `4da8153711a4d37afbdea9cdc789db20ac9d3f4a`. Remote paths before shutdown:

- `/home/ubuntu/projects/point4d-adaptive-context/outputs/r4-200-fixed48/`
- `/home/ubuntu/projects/point4d-adaptive-context/outputs/r4-200-fixed64/`
- `/home/ubuntu/projects/point4d-adaptive-context/data/prepared/r4-200-pilot/`

A small archive with every run artifact, raw predicted tracks, shared-contract exports, scores, manifests, environment records, checkpoint identity, and setup logs was copied to the parent project's `thunder-backups/point4d-scored-results.tar.gz`. All 42 contained files and the archive were checksum-verified locally. The matching extracted copy is `thunder-backups/scored-results/`. Weights and ground-truth datasets were not copied to the laptop. Ground-truth SHA256 and the exact deterministic regeneration script/dataset revision are retained. A separate complete Git bundle preserves both students' source histories and the new branch. At the student's later explicit request, source and the small artifact archive were published to the private repository on `part-a/experiments`; see [artifact contents and reconstruction](../../results/ARTIFACTS.md). Original `part-a/baseline` remains untouched.

## Parallel implementation status

Implemented `handoff.py` immutable snapshots, `paired_runner.py`/`collect_pairs.py` equal-endpoint candidate collection, and `runner.py`/`run_policy.py` direct and inspect/extend execution. The combined 52 CPU tests pass, including branch isolation, same-time handoff, overlap/terminal handling, source-frame mapping, rejected-pass cost retention, raw-pass/failure journaling, contracts, and overwrite refusal.

These new execution paths have NOT been verified on a real GPU. The user requested shutdown after the two scored baselines, so no additional GPU jobs were launched. Next session, first compare stateful fixed48 against pinned upstream on identical inputs, then verify branch-order isolation and scripted accept/extend paths. Only after those checks collect actual paired data and run validation-selected policies on separate held-out scenes. Confidence thresholds remain untuned; the CLI requires explicit acknowledgment for exploratory use.

Example after restoring/rebuilding the GPU environment:

```bash
.venv/bin/python scripts/collect_pairs.py --manifest data/prepared/r4-200-pilot/runner_manifest.json --sequence-manifest data/prepared/r4-200-pilot/sequence_manifest.json --prefix-chunks 1 --endpoint-frame 199 --scoring-start-frame 88 --output outputs/NEW-pair
.venv/bin/python scripts/run_policy.py --manifest data/prepared/r4-200-pilot/runner_manifest.json --sequence-manifest data/prepared/r4-200-pilot/sequence_manifest.json --policy verification_extend --output outputs/NEW-policy-check
```

The latter is an explicitly scripted integration check, not a tuned policy. Do not claim GPU equivalence, trained scheduling, or held-out improvement from the CPU tests.

## Latest grading audit and shutdown

Fetched Viv's latest main `53cea39985355ac5ae17aee235854a28d71d9c5c`. Its `metrics.py` and `evaluate.py` are byte-for-byte identical to the versions used to score both runs on Thunder. The only contract difference is the documented additive natural-occlusion condition. `results/r4-pilot/pointodyssey-r4-200-grades.json` verifies original score checksums, prediction/export equality, finite values, frame/query IDs and measured cost records. This was an audit of existing real ground-truth scores, not a new inference or ground-truth evaluation. Mean APD is the arithmetic average of the four reported distance-threshold accuracies.

The 64 setting has lower EPE and post-reappearance error and higher mean APD on this clip. The first-failure survival metric is poor for both and slightly lower for64 (0.0160 versus0.0180), so it is not an across-all-metrics improvement.

After explicit user confirmation, instance0 was deleted without a snapshot; the console showed zero total/running instances. No ongoing GPU or snapshot-storage charge remains for this experiment. Cloud source/output backups are on the private `part-a/experiments` GitHub branch. A future GPU session requires a newly approved instance and environment/data reconstruction from the saved instructions.

## Later GPU verification and paired batch

The previously pending tracker/policy GPU checks have now passed on120frames/32queries, and three same-state pairs on the200frame clip are scored. See [PAIRED_EXPERIMENTS.md](PAIRED_EXPERIMENTS.md) for exact scopes, results, source versions, artifacts and remaining held-out requirements.
