# Three-length execution preparation and handoff

Execution update, November 20, 2026: the newly approved two-sequence development batch is complete, all raw outputs are backed up, and instance `tex976dh` was deleted without a snapshot. Thunder verified zero instances at 14:26 UTC (09:26 America/New_York). Estimated compute cost was $0.245, below the approved $0.70 cap. The measured results and learning-gate outcome are recorded at the end of this document; the earlier sections retain the preparation/proposal history.

## Preparation history before session3

The approved 48/64 GPU batch was complete. Its real results, raw predictions, confidence exports and shutdown receipt are on `part-a/experiments`. Thunder instance `d3pbh4un` was deleted without a snapshot; the verified shutdown receipt reports zero instances. No new GPU session was started for this preparation.

This separate `part-a/three-way-prep` branch prepares the expanded 32/48/64 plan in Viv's main commit `724133124ab9bef6e90c737a832827675584c691`. It does not replace the completed experiment or establish that 32-frame inference works on the real model.

## CPU preparation checkpoint before session3

- Explicit version 0.2 sequence/result/decision contracts and a three-branch record. Version 0.1 defaults and saved 48/64 artifacts remain supported.
- Fixed-32 execution, independent 32/48/64 branches from a shared fixed-48 predicted prefix, and fixed-48 continuation to a common endpoint. All attempted passes, prefix costs and raw predictions are retained. Collection never reads annotations.
- Three-way random direct and inspect-48-then-select execution. A 32-frame retry after inspecting 48 records the observation frontier and charges the rejected 48 pass; it is not a causal direct selection.
- Three-way scoring through the existing Part B metrics, with identical frames and query IDs within each triple. Hindsight winners are diagnostic labels. Branches with missing or nonfinite predictions are excluded from winner selection, with coverage and reasons saved alongside unchanged raw metric summaries. Measured costs are required unless synthetic checks explicitly opt out.
- An expanded upstream/stateful and branch-order correctness harness. Its 32-frame path is CPU-tested but GPU-unverified; the original tolerances are unchanged.
- All 119 local tests pass. These checks establish execution semantics and compatibility, not tracking performance.

Viv's actual current main workflow (`prepare_manifests.py`, `evaluate.py`, `build_labels.py`) also passed a CPU CLI check on its constructed fixture. The unmeasured-cost check correctly rejected the fixture. See `results/viv-main-pipeline-check.json`; these are synthetic checks, not additional real experiment scores. Main has no `train_controller.py`, `plot_results.py`, trained scheduler or real held-out manifest at this revision.

## What the existing results establish

On one 200-frame development clip, fixed64 had lower tracking error than fixed48. Three correlated same-state 48/64 cases from that same clip also favored64. This verifies the tracker, state branching and first data-collection path on the tested input. It does not show that an adaptive or learned policy improves on fixed64, and is insufficient to fit and test one. See `PAIRED_EXPERIMENTS.md` and `REAL_EXPERIMENTS.md` for measurements and limitations.

## What remains for the expanded policy comparison

1. Declare real train/validation/test manifests with disjoint scene families and frozen point/frame selection. Keep the current robot clip in development. More windows from this one scene do not create a held-out test set.
2. The declared fixed32/48/64 tracker and branch-order gates are now complete on both tested inputs. Three-way direct/random/inspect-and-shorten policy execution still needs its own real-GPU verification in a future approved session.
3. The six declared development triples are now scored, and all prefer64. Do not train from these constant action labels. If continuing the learned-policy study, obtain more varied development data and reassess the predeclared gate before training. Keep costs separate from errors and retain failed/rejected passes.
4. Part B supplies the validation-selected confidence selector/settings, and a frozen learned-policy loader, weights and feature/normalization contract if the training evidence supports one. No thresholds or learned model were invented here.
5. Execute matched held-out fixed32/48/64, random, confidence and supported learned policies; compare accuracy and measured end-to-end costs. Generate plots from these real results and back up everything before approved shutdown.

## Future commands (not executed on a GPU here)

Rebuild the pinned environment, weights and public data on the remote instance using `THUNDER_BASELINE.md` and the earlier run manifests. Keep datasets, weights and credentials off the laptop and out of GitHub. Prepare a new sequence output directory with `prepare_pointodyssey.py --lengths 32 48 64`; legacy preparation defaults remain 48/64. Do not silently relabel old manifests.

The following placeholders refer to files on a future remote instance. Each output directory/file must be new. Run the full three-length correctness gate first:

```sh
python scripts/verify_tracker_gpu.py --manifest RUNNER --output NEW_GATE --lengths 32 48 64
python scripts/collect_triples.py --manifest RUNNER --sequence-manifest V02 --output NEW_TRIPLE --prefix-chunks 1 --endpoint-frame 199 --scoring-start-frame 88 --dry-run
```

Only after budget approval and a passing real-GPU gate, omit `--dry-run` to collect. A scoring start of88 preserves the first existing pair's common interval; the collector default instead starts immediately after the32 candidate. Declare the interval before inference and use the same interval for every branch. Ground truth is loaded only by the separate scoring step:

```sh
python scripts/score_triples.py --triple NEW_TRIPLE/triple_record.json --ground-truth GT --manifest V02 --out NEW_SCORE.json
```

The scorer requires measured costs by default. Do not use `--allow-unmeasured` for experimental claims. Existing legacy confidence/random selectors remain two-way; the runner explicitly rejects missing three-way confidence or learned selectors.

## First batch proposal, subsequently approved and completed

`configs/three-way-development-proposal.json` declares the next bounded development batch. It is the original planning record, not an input to the legacy paired-batch CLI. The student subsequently approved it; the executed approval and lifecycle receipts are preserved with the results.

Use the first200frames of both sequences already known from the small pinned sample archive: `r4_new_f` and `scene_d78_0318_3rd`. Each has32queries, overlap8 and input294x518. Keep both in development/train. Six fixed runs compare32/48/64 on the same points within each clip. Six same-state triples (three boundaries per clip) supply18candidate branches, each continued with fixed48 to frame199. Scoring begins at88,128 or168 for the corresponding boundary, equally for all three branches within a comparison. Do not treat overlapping rows as independent samples.

The second sequence needs remote inspection of its initial image, segmentation mask and scene metadata to identify one foreground object. Its mask color is not established yet; the robot-specific default must not be reused blindly. Freeze the query selection/manifests before inference, verify annotation projection, and skip a clip that fails the declared input checks. This is part of remote preparation, not evidence that the second clip is ready today. The preparation script takes an explicit `--color` and now names non-robot object metadata after its actual source sequence while preserving the original robot label.

Proposed machine: one A6000 with48GB VRAM,6vCPU,48GB RAM and100GB disk. Thunder's official pricing page checked November20,2026 lists$0.35/hour and includes the first100GB disk. Estimate45–90minutes including reconstruction, gates, inference, scoring and backup; request a maximum120minutes/$0.70. This is a planning estimate, not a runtime guarantee. Preserve20minutes for backup/shutdown and stop launching inference after90minutes. No bigger dataset archive or paid snapshot is included. Verify the actual console/API quote before creation and ask again if it differs.

The small archive has only two sequences, so this batch does not establish separate train/validation/test sets. Additional scene families and Part B's frozen policy are needed for that comparison. Current public archive sizes are approximately20.4GB for validation and26.5GB for test; these would be a separate remote data/setup scope, not laptop downloads or part of this proposed batch. Source: [PointOdyssey files](https://huggingface.co/datasets/aharley/pointodyssey/tree/4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb) and [Thunder pricing](https://www.thundercompute.com/pricing).

The student approved this budget, and Part A completed setup, declared runs, scoring, artifact verification and no-snapshot deletion. Part B can use the saved data for analysis and plots; any future training requires evidence that passes the gate, scene-family-disjoint manifests and frozen validation settings before a held-out comparison. No message was sent to the collaborator by this preparation.

## Completed two-sequence development batch

The student approved this exact batch and a new A6000 session capped at two hours / $0.70. Only `main` was accessible, and Thunder's live API confirmed the $0.35/hour A6000 rate. Browser controls were unavailable in this turn; the already approved API token/dedicated SSH key enabled setup and shutdown. The current supported `base` template was used after the documentation's `ubuntu-22.04` template was rejected without creating an instance. An initial restoration working-directory error was corrected before inference; its log was retained. Project and upstream tracked source remained clean.

Execution used commit `6604083cbeb0e227a6c129abc00df5cb2d852157`, the original pinned upstream/checkpoint/dataset revisions and isolated Python 3.10 / Torch 2.6 + CUDA 12.4 environment. The sample contained both declared sequences. Robot input selection reproduced the original ground-truth hash. The person clip used initial-mask BGR 63,38,217 on the standing person's torso; selection was frozen before inference. Projection p95 was 0.440 px for the robot and 0.311 px for the person. All 32 robot points, but only 3 of 32 person points, moved more than 5 cm in world coordinates over these 200 frames; the latter is a lower-motion example, not a matched-motion controlled scene.

On each clip's first 120 frames / 32 queries, stateful fixed 32/48/64 matched pinned upstream and forward/reverse candidate evaluation preserved the incoming state. Original tolerances `atol=1e-4,rtol=1e-3` were unchanged. These gates verify the tested tracker/branch paths; new three-way random/inspect-and-shorten policy rollouts remain GPU-unverified.

All six independent 200-frame baselines used one recorded warmup per setting:

- Robot: EPE 32=1.253161 m; 48=1.077912 m; 64=0.562301 m. Measured tracking times were 26.496 s, 25.198 s and 26.813 s respectively.
- Person: EPE 32=0.128028 m; 48=0.096765 m; 64=0.092379 m. Tracking times were 26.394 s, 25.243 s and 26.773 s respectively.
- Peak allocated memory for 32/48/64 was 17.488/23.494/29.507 GiB on each clip. Smaller context reduces peak memory here; it was not automatically faster. These are single measured repeats, not timing uncertainty estimates or matched-FLOP comparisons.

All six same-state triples completed at boundaries 40/80/120, with common scoring intervals 88–199, 128–199 and 168–199 respectively. Every branch continued with fixed 48 to frame 199. Fixed 64 had the lowest EPE in every triple.32 beat 48 at the first two robot boundaries but never beat 64. Exact per-branch scores, coverage, frame/query IDs and complete costs are in `results/pointodyssey-two-scenes-threeway-summary.json`.

The existing plan's action-variation gate did not pass: all six hindsight labels are 64. No scheduler was trained or confidence threshold tuned. Two development scenes and six overlapping temporal rows cannot establish held-out adaptive improvement. The earlier three robot 48/64 pairs overlap the current robot boundaries and must not be counted as additional independent samples. Retain this result; further data collection is a separate decision, not a reason to train a classifier that merely repeats 64.

The comparison ledger includes 140 actual passes:34 measured baseline passes,34 warmup passes,12 recomputed prefix passes,18 candidates and42 continuations. Per-pass runtime, collection wall time (including snapshot/journal work), loading, and end-to-end wall time are retained separately; their scopes overlap and must not be added. Correctness-gate command wall time is retained separately from those 140 comparison passes. FLOPs remain unmeasured. Existing Part B scorer semantics, including its post-reappearance count-field caveat, were preserved.

## Verified artifacts and shutdown

- `results/pointodyssey-two-scenes-threeway-artifacts.tar.gz`: all 277 result/log/source/provenance files, checksum-verified locally. SHA256 `bda1d3b680b27c9160a879d17ada16aa8771ef9b472fb9120733eaf6ca7b9a84`.
- `results/pointodyssey-two-scenes-threeway-inspection.json`:122 prediction NPZ files loaded with `allow_pickle=False`; zero nonfinite numeric values. Rebuilt robot 48/64 tracks match the earlier NPZ bytes and trajectory/confidence/frame/query arrays exactly.
- `results/pointodyssey-two-scenes-threeway-features.json` and companion archive: six direct and six standard-pass feature rows, with 36 hashed files. Only the last shared-prefix pass and first 48 candidate were read; no annotation, 32/64 candidate or future-continuation prediction was used. Feature settings remain explicitly untuned.
- `results/thunder-session-3-cloud-backup.json`: private GitHub commit `42a80fe5f22df6819d6d633b36875688f00e72d8` and committed archive bytes verified before deletion; original baseline 746f047, Viv main 7241331 and executed 6604083 histories all remain reachable.
- `results/thunder-session-3-shutdown.json`: deletion of the exact approved instance `tex976dh`, no snapshot, zero instances verified. Conservative estimate: 42 billable minutes / $0.245, not an invoice.

Weights, original images, real ground-truth datasets and credentials are absent from the backups and GitHub. They stayed on the remote instance and were removed with it. Pinned public identities, preparation code, selected IDs, camera transform and ground-truth hashes permit reconstruction. Summary and feature exports use only saved local outputs and require no GPU; the feature exports completed after shutdown. All 134 current CPU tests passed. No student report draft or held-out learned-policy result was produced.

## Development figures and next protocol decision

`results/development-figures/` contains PNG and vector PDF versions of the fixed-baseline accuracy/runtime/memory comparison and the same-state diagnostic comparison. `generation.json` records the audited input hash, figure hashes, script hash and derived percentages. `scripts/plot_development_batch.py` reproduces these figures from the summary JSON in a new output directory. Only local saved summaries were used; no GPU, model or annotation access was needed.

Relative to fixed48 in this session, fixed64 reduced EPE by 47.83% on the robot and 4.53% on the person, while tracking time increased by 6.41% and 6.06% respectively. Peak allocated memory increased by 25.59% (6.01 GiB) on both. These timing differences come from one measured run per setting and have no uncertainty estimate. Different benefits across clips motivate studying the accuracy/cost tradeoff, but the current pure-error hindsight labels remain constant 64 and do not pass the agreed training gate.

The next useful decision with Part B is to declare the desired cost/accuracy objective before further validation or test collection, consistent with the instructor's compute-normalization feedback. If continuing the adaptive study, use additional independent development scenes and scene-family-disjoint validation/test manifests, freeze the confidence settings or justified learned policy on validation data, then execute the matched held-out policies. Existing clips stay in development. The original action-variation gate remains recorded; no cost penalty or threshold was tuned here.

An adaptive rollout that ever selects 64 still requires memory capacity for its peak. These fixed-policy bars do not demonstrate adaptive peak-memory savings. FLOPs and a compute-matched policy comparison remain unmeasured. The current tracking integration and declared development collection are complete; final frozen-policy execution remains a later Part A step after Part B's inputs are ready. No new GPU budget was requested or spent for these figures.
