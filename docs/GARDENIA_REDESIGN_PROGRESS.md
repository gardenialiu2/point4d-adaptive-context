# Gardenia execution receipt, November 29, 2026

## Approved two-GPU validation launch

Gardenia approved $15 total and deletion of only new task resources after verified backup, then requested more GPUs. A new instance (ID3, UUID4taaiz3g) has two80GB A100s. The active declaration is configs/requested-validation-parallel/declaration.json: one full validation video and all38settings per GPU, still76runs and zero warmups. Each video retains both fixed controls on its assigned physical GPU; summed video runtimes are GPU work, not elapsed parallel completion time. The setup guardian is active independently of the laptop. A new snapshot was restored to a temporary task-owned A6000; probe/source hashes and a failed-attempt fixture survived. The exact temporary instance was deleted only after its READY backup, and API absence was acknowledged. All three preexisting A6000s and the old historical snapshot are protected. Tracking has not started; pinned environment/data restoration is underway.


## Final single-pass CPU preflight

The isolated validation integration passes all 376 collected CPU tests; setup/supervisor shell syntax checks pass. It preserves the prior six-length collector/importer and old protocol, supports an explicit one-pass/no-warmup protocol, and validates reported scores from raw tracks/journals plus frozen input/model/source identities. Fixed48/fixed64 references run first. New host preparation pins checkpoint/archive revisions and verifies actual decoded RGB/query bytes. Task-owned service recovery has tested failure paths; live guest backup/readback and exact-instance deletion are still unverified until newly approved task resources exist. No paid validation inference has started. See `validation-cpu-preflight.json`, `validation-launch-plan.json`, and `validation-single-pass-estimate.json` under results/redesign-prep-20261129. The proposed $15 total covers this entire validation batch and bounded recovery checks/storage; it is not yet approved.


## Single-pass validation update (current)

Gardenia approved a single-pass validation screen in chat: one measured full-video run per configuration/video and no separate warm-up rollouts. The active batch is Vivian's 36 all-new-target no-r0 settings plus shared fixed48/fixed64 references on `ani1_new_f` (1,439 frames) and `ani16_new_` (1,515 frames): **76 measured runs total, zero warmups**. Retain the older 228-measurement / 228-warmup declaration as superseded preparation, not an active job. No repeat variability can be inferred from the screen. Each job loads a fresh model process; startup inside the execution window is included, while loading/input preparation remain separately recorded. Repeat shortlisted configurations later under a controlled warmup protocol.

Vivian's `scheduler-short-menu` commit `4648f9d21ee6f6e3c99c3bc98324efccc9b8273b` supplies all four refits and versioned contracts; the selected package uses 88 training rows after excluding r0. No new fitting or delivery from Vivian is required for this batch. Strict-feature integration uses four fixed48 bootstrap chunks before learned decisions; fixed64 starts with the common initial48. These integration details must accompany the launch approval and report.

CPU configuration/report checks do not verify a live host backup/deletion cycle. Paid validation remains unlaunched and unapproved; the existing $10 authorization is preparation-only. Fresh ordinary/heavy test preparation remains a later task, after human validation selection; no test scores have been opened.

No paid redesign compute has been created or launched. No learned policy has been refitted, selected, or tested here. Vivian's branches, existing results, and paper TODOs are preserved; no message was sent to Vivian and no paper prose was changed.

## Current scope update

The prepared mixed-history jobs and their fixed48 extra-data control are deferred. Their code/call counts/costs below are retained preparation artifacts, not the active job. Automatic 1.0×/1.25×/1.5× policy selection has been removed; report validation accuracy/runtime for Gardenia/Vivian to choose. Vivian's new November29 push must be checked before repeating any rescoring or fitting.

## Completed preparation

- Read the execution handoff and plan at live docs head `c5ab58e67f2647a4aeb7ccd1f890c8acd693a60f`. The isolated execution branch starts at six-length integration `f3ffd64ef35770ccc432a02b7be6ca56ec6a2207`. The earlier runtime source is `6511307fb5828c2af1e964c7a1e108b175b03233`. Vivian's live `scheduler-improved` remains identical to `29b846f974aff4360b9b4291376b5fcbda52a9c3`.
- Verified the portable handoff's 7,618,253 bytes and SHA-256 `79bd1a32a1f00bbf90f31c861200145d1fffdcb2a3432599a2c61d43cfc8f75c`; extracted to a fresh directory and passed its smoke check. This reproduces the real saved example's hashes, identities, and labels; it is not a new deployed-policy result.
- Recorded the exact original 98 state/run/archive row list in `results/redesign-prep-20261129/training-v2/original98_rows.json`. Completed 100 was not substituted. Vivian's actual selected training-run hashes remain unconfirmed.
- Verified one saved raw archive and inner annotation hash for each of ten historical training videos. Ranked the same 32 saved training queries using annotation visibility/validity, without using candidate errors. Selected `kitchen_gfloor_ego2` and `r0_new_f_` as relatively heavy training, and `ani_new_` and `scene_j716_3rd` as relatively ordinary training. These are training-only designations over the first 1,000 frames, not fresh heavy tests.
- Expanded the exposure audit from 29 to 46 sequence IDs, with conservative family aliases, prior annotation inspection separated from tracking exposure, and persistent exclusions. Newly recovered prior inspections include rejected character/GSO clips and the earlier more-videos run. The audit is explicitly incomplete until the broader pool and remaining prior manifests are checked.
- Implemented mixed histories in the existing collector. Fixed initial 48, fixed 32/fixed 64 and seeded uniform six-length schedules are outcome-independent. The seeded generator is versioned SHA256 rejection sampling, seed 20261129, with one frozen sequence per video/policy. States use `first_unprocessed_model_index >= target`, targets 200/400/600/800, at least three completed chunks, full 128 fit, and no duplicate achieved state.
- Actual accepted lengths, three newest completed chunks, explicit presence masks, raw prefix outputs, state/file fingerprints, frame/query identities and costs are retained before branching. All-new scoring excludes processed overlap. Six branches share the predicted incoming state and continue at fixed 48; only the final continuation truncates. The old v0.2 default is preserved. No feature is silently filled with zero; extraction awaits the versioned contract.
- Frozen declarations price deterministic prefix replay and a fresh model load per boundary. The 48-state mixed stage has288 candidates, 3,059 continuations, 601 prefix calls: 3,948 model calls. Each individual declaration includes exact model/source boundaries and branch windows. This is an unmeasured job plan.
- Only 40 new fixed 48 states remain on the same four first 1,000-frame videos after historical boundary exclusion. Their 240 candidates and 3,480 total model calls are declared. A 40-row mixed subset, ten per video, is selected by a frozen outcome-blind hash rule for a matched40-versus40 comparison. The full 48 mixed states remain available as the larger collection. Do not claim a 48-row matched control; verify actual state IDs before exporting either training set.
- Added strict input preparation through the existing importer/bridge: full videos for heavy/stress, first 1,000 for ordinary, stride 1, 32 initially visible/valid queries, rigid transforms, initial and sequence projection checks at 2 px, finite valid coordinates, readable RGB, source/prepared hashes, dimensions and fit. This tool has not been run on unavailable fresh source videos. Ranking uses those exact evaluation queries; invalid annotations break hidden runs. Vivian must freeze the versioned metric contract before collection.
- 129 relevant CPU tests passed, including branch reordering, state/raw-prefix mutation detection, aliasing, coverage, source offsets/stride rejection, all-new masks, terminal cases, v0.2 contracts, importer/bridge and lifecycle guards. `synthetic-state-isolation.json` is explicitly a two-query CPU double with unmeasured costs. Neither synthetic success nor historical timing replaces the real GPU gate.

## Cohorts and heavy videos remain open

`results/redesign-prep-20261129/cohorts/` contains `candidate_inventory.json`, `family_aliases.json`, `exposure_audit.json`, and a deliberately **not frozen** `cohorts.json`. Fresh ordinary 5, full-video heavy 5, and new validation 3 ordinary+ 2 heavy are not yet prepared. No fresh test score has been opened.

The five known stress clips remain full-video regression cases; the two kg views share one conservative family. They are not five new independent test families. The cached 15-sequence validation inventory cannot supply the new cohort by assumption.

The pinned Hugging Face tree was read successfully and saved with archive hashes in `dataset-tree.json`. The source offers sample 3.3 GB, test 26.5 GB, validation 20.4 GB, and a multipart train archive totaling 134.3 GB. Individual source annotation/RGB files are not exposed by that tree. The laptop has about 4.5 GiB free. No bulk archive or checkpoint was downloaded. Completing fresh input preparation needs suitable existing storage/CPU access to the broader annotations, RGB, and family metadata. Source scarcity is separate from Vivian's dependencies.

## Compute, backup and deletion evidence

Thunder authentication and read-only inventory/pricing/availability/quotas work. Snapshot `lS6yyEWWvd3M00dMRJf3`, `point4d-flight-resume-20261124`, is READY, minimum 100 GB. Its present contents, access after restoration, actual billed stored bytes, and complete RGB/checkpoint availability remain unverified. The snapshot is preserved. CPU sandbox quota is 0, so a free connected sandbox is not an available preparation host.

The running instance 0 / UUID `j06d9c9h` is unowned for this task. It has not been used, modified, stopped or deleted. A new ownership record must bind account, workspace, immutable UUID, displayed ID, creation time, task tag, GPU and host. Numeric IDs alone never authorize deletion.

A new 192-byte probe was uploaded to Drive and independently downloaded. Exact bytes and SHA-256 `0c2173882a813c2fca098a4cf9bc18ebf3677c40ab327b0deeecf1c615ed8317` matched. Durable file: https://drive.google.com/file/d/1muKAvUA3srJQcrtLq-hZoFe8foj8QG_f/view . Receipt: `backup-roundtrip.json`. This verifies laptop-to-Drive only. Task-host-to-off-host transfer, failure-record preservation and autonomous acknowledgements still require verification.

The inspected earlier runtime backup bundler verifies archive and inner member hashes, and its receiver acknowledges an off-host copy. Its transport relies on laptop SSH/SCP, which does not satisfy this execution agent's connected-tool restrictions or laptop-independent recovery requirement. It was inspected, not run or presented as a verified new controller.

`redesign_lifecycle.py` supplies fail-closed ownership/deletion guards and a launch gate. CPU mocks reject ID reuse, UUID/host/account/workspace/creation-time/GPU mismatches, the protected unowned UUID, missing confirmation and false deletion success. A mock is not actual deletion evidence. There is no deployed, independently persistent backup/watchdog controller yet. Do not rent until that controller, failure paths, hard deadline and exact-instance deletion have operational verification. Explicit task-resource deletion authorization must be recorded before a real delete.

## Cost forecast; no cap requested yet

`cost-estimate.json` derives costs from exact planned calls and the preserved measured A100 animal8 ledger. It separately retains raw seconds, allocated memory and reserved memory. Historical 128-frame peak reserved memory is 55,348,035,584 bytes, above 48 GB, so the current estimate uses one 80 GB A100 at the live $1.09/hour rate. A6000 was unavailable; L40 was available but its 48 GB capacity is not established as feasible for this execution scope.

Estimated collection ranges: mixed 48 only **$5.81–$11.17**; mixed 48 plus fixed 48 control 40 **$9.41–$16.57**. A hypothetical48-row control extension is separately priced at up to $17.65, but those additional eight same-video states are unavailable under the current temporal extent. These ranges include provisioning, download time, repeated prefix/model loading, input/serialization allowance, profiling/warmup allowance, backup, a 50% upper execution failure allowance and 15 minutes deletion reserve. They are scenarios based on one historical boundary, not confidence intervals or new measurements.

Full-policy validation and fresh tests are excluded because policies/grids and fresh full-video durations are absent. Additional disk and continuing snapshot storage are excluded. The snapshot rate is $0.00006849/GB/hour; 100 billed GB would be about $0.164/day, but minimum restore disk is not proof of actual billed size.

After preparation is resolved, present the revised estimate and obtain a new cap for this task. Then collect one real training boundary, audit isolation/raw passes/query-frame coverage/scorer compatibility/backup, and update the forecast. Stop expansion if it exceeds the cap. G4 needs three matched validation repetitions, one warmup protocol, actual full-policy overhead and physical-GPU references. Do not refit/select Vivian's policies or retune on fresh tests.

## Exact commands

Run from the isolated checkout. These commands retain failed attempts by requiring fresh output directories.

```sh
python3 -m pytest tests/test_mixed_history.py tests/test_redesign_cohorts.py tests/test_redesign_lifecycle.py tests/test_triple_runner.py tests/test_handoff.py tests/test_three_way_contracts.py tests/test_sixway_validation.py tests/test_pointodyssey_importer.py tests/test_input_bridge.py tests/test_triple_feature_export.py -q
python3 scripts/check_redesign_launch.py --receipt results/redesign-prep-20261129/launch-gate.json
```

The launch check currently exits 2 with explicit blockers; that is the intended result. To prepare source inputs on suitable storage:

```sh
python3 scripts/prepare_redesign_inputs.py --candidates /data/frozen-source-candidates.json --output /data/redesign-prepared-attempt01
python3 scripts/plan_mixed_history.py --sequence-manifest /data/training-video/imported/sequence_manifest.json --policy seeded --seed 20261129 --output /data/video-seeded-plan-attempt01
python3 scripts/collect_triples.py --manifest /data/training-video/inputs/runner_manifest.json --sequence-manifest /data/training-video/imported/sequence_manifest.json --prefix-plan /data/video-seeded-plan-attempt01/target-200.json --output /data/dry-run-attempt01 --dry-run
```

Source candidate JSON has a `candidates` list; each entry explicitly supplies `sequence_id`, `split`, `extent` (`full` or `first1000`), `annotation`, `annotation_sha256`, and `rgb_root`. Its list order is the predeclared replacement order. No final source candidate list is fabricated here. Match the new importer manifest hashes to each job declaration. A real collection command removes `--dry-run` and supplies pinned `--upstream-root` and `--checkpoint`, and supplies `--launch-receipt /data/verified-launch-receipt.json`. Real mixed-history inference refuses a missing or failing receipt before loading the model.

## Required handoffs

Before new GPU labels: Vivian's versioned all-new/delayed scorer with golden CPU example; six-feature extractor/history contract with units, missingness, normalization and accepted lengths; actual original training row hashes; and versioned occlusion ranking/metric definitions. Existing verified features/models remain historical controls and should be reused when identities/definitions match.

Before learned-policy rollouts: fitted files for the redesigned models, chooser/coefficients/grid, runtime estimator, memory feasibility limit, source/model/scorer hashes, exact training rows and working loader. No model fitting or coefficient selection has been done on Vivian's behalf.

Before completing Gardenia's remaining preparation: broader source annotations/RGB/family metadata on suitable storage, and a reliable laptop-independent controller with verified host backup and exact-instance deletion. These are not solved by receiving model files.

G1 restore is verified. G2 is partial. G3 code/declarations and CPU checks are complete for review; real collection and contract integration remain open. G5 is partial and the launch gate is closed. Real collected boundaries 0; redesigned validation 0; frozen policies 0; fresh tests 0. G6 measured figures/paper updates remain dependent on those real results.
