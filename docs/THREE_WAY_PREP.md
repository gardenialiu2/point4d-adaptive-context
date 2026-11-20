# Three-length execution preparation and handoff

The approved 48/64 GPU batch is complete. Its real results, raw predictions, confidence exports and shutdown receipt are on `part-a/experiments`. Thunder instance `d3pbh4un` was deleted without a snapshot; the verified shutdown receipt reports zero instances. No new GPU session was started for this preparation.

This separate `part-a/three-way-prep` branch prepares the expanded 32/48/64 plan in Viv's main commit `724133124ab9bef6e90c737a832827675584c691`. It does not replace the completed experiment or establish that 32-frame inference works on the real model.

## Completed and checked locally

- Explicit version 0.2 sequence/result/decision contracts and a three-branch record. Version 0.1 defaults and saved 48/64 artifacts remain supported.
- Fixed-32 execution, independent 32/48/64 branches from a shared fixed-48 predicted prefix, and fixed-48 continuation to a common endpoint. All attempted passes, prefix costs and raw predictions are retained. Collection never reads annotations.
- Three-way random direct and inspect-48-then-select execution. A 32-frame retry after inspecting 48 records the observation frontier and charges the rejected 48 pass; it is not a causal direct selection.
- Three-way scoring through the existing Part B metrics, with identical frames and query IDs within each triple. Hindsight winners are diagnostic labels. Branches with missing or nonfinite predictions are excluded from winner selection, with coverage and reasons saved alongside unchanged raw metric summaries. Measured costs are required unless synthetic checks explicitly opt out.
- An expanded upstream/stateful and branch-order correctness harness. Its 32-frame path is CPU-tested but GPU-unverified; the original tolerances are unchanged.
- All 119 local tests pass. These checks establish execution semantics and compatibility, not tracking performance.

Viv's actual current main workflow (`prepare_manifests.py`, `evaluate.py`, `build_labels.py`) also passed a CPU CLI check on its constructed fixture. The unmeasured-cost check correctly rejected the fixture. See `results/viv-main-pipeline-check.json`; these are synthetic checks, not additional real experiment scores. Main has no `train_controller.py`, `plot_results.py`, trained scheduler or real held-out manifest at this revision.

## What the existing results establish

On one 200-frame development clip, fixed64 had lower tracking error than fixed48. Three correlated same-state 48/64 cases from that same clip also favored64. This verifies the tracker, state branching and first data-collection path on the tested input. It does not show that an adaptive or learned policy improves on fixed64, and is insufficient to fit and test one. See `PAIRED_EXPERIMENTS.md` and `REAL_EXPERIMENTS.md` for measurements and limitations.

## What is still needed for the expanded comparison

1. Declare real train/validation/test manifests with disjoint scene families and frozen point/frame selection. Keep the current robot clip in development. More windows from this one scene do not create a held-out test set.
2. Obtain a new GPU budget approval, then verify fixed32 against pinned upstream and all three branch orders at the declared tolerance before collecting or interpreting 32-frame results.
3. Collect varied same-state triples on training/development scenes. Assess whether there is useful choice variation before training. Keep costs separate from errors and retain failed/rejected passes.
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

## Concrete first batch proposal

`configs/three-way-development-proposal.json` declares the next bounded development batch. It is a planning record, not an input to the legacy paired-batch CLI. No paid session has been authorized by this proposal.

Use the first200frames of both sequences already known from the small pinned sample archive: `r4_new_f` and `scene_d78_0318_3rd`. Each has32queries, overlap8 and input294x518. Keep both in development/train. Six fixed runs compare32/48/64 on the same points within each clip. Six same-state triples (three boundaries per clip) supply18candidate branches, each continued with fixed48 to frame199. Scoring begins at88,128 or168 for the corresponding boundary, equally for all three branches within a comparison. Do not treat overlapping rows as independent samples.

The second sequence needs remote inspection of its initial image, segmentation mask and scene metadata to identify one foreground object. Its mask color is not established yet; the robot-specific default must not be reused blindly. Freeze the query selection/manifests before inference, verify annotation projection, and skip a clip that fails the declared input checks. This is part of remote preparation, not evidence that the second clip is ready today. The preparation script takes an explicit `--color` and now names non-robot object metadata after its actual source sequence while preserving the original robot label.

Proposed machine: one A6000 with48GB VRAM,6vCPU,48GB RAM and100GB disk. Thunder's official pricing page checked November20,2026 lists$0.35/hour and includes the first100GB disk. Estimate45–90minutes including reconstruction, gates, inference, scoring and backup; request a maximum120minutes/$0.70. This is a planning estimate, not a runtime guarantee. Preserve20minutes for backup/shutdown and stop launching inference after90minutes. No bigger dataset archive or paid snapshot is included. Verify the actual console/API quote before creation and ask again if it differs.

The small archive has only two sequences, so this batch does not establish separate train/validation/test sets. Additional scene families and Part B's frozen policy are needed for that comparison. Current public archive sizes are approximately20.4GB for validation and26.5GB for test; these would be a separate remote data/setup scope, not laptop downloads or part of this proposed batch. Source: [PointOdyssey files](https://huggingface.co/datasets/aharley/pointodyssey/tree/4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb) and [Thunder pricing](https://www.thundercompute.com/pricing).

The student only needs to decide whether to approve this new compute budget. Part A can handle setup, declared runs, scoring with the existing metrics, artifact verification and no-snapshot deletion. Part B can concurrently prepare the three-way confidence selector, guarded trainer/loader and plots, then supply scene-family-disjoint manifests and frozen validation settings before a held-out comparison. No message is sent to the collaborator by this preparation.
