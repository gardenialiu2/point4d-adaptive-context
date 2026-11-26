# Point4D scheduler experiment handoff

Updated November 26, 2026. Audience: Gardenia, Vivian, and the next execution agent.

## November 26 GitHub update and proposed shared plan

**Review follow-up:** [the completed code and result review](VIVIAN_SCHEDULER_REVIEW_20261126.md) checks the new Drive records and training-feature statistics. All 40 saved run/score pairs agree with the published tables, with matched inputs/device/checkpoint within each video. Seven core source hashes match the improved branch. Two CPU tests fail because the feature schema changed without changing model version compatibility. The results remain exploratory: the new selection procedure differs from the original full-video runtime rule, and model-weight hashes/per-pass backups are absent from the inspected run folders. See the review before scheduling or interpreting another experiment.

**New collaborator work changes the status below.** The November 25 sections remain the record of Gardenia's original three-feature, full-video validation. The statements that tests and high-occlusion runs had not run apply to that earlier experiment. GitHub now contains a separate six-feature experiment with reported test and occlusion results. Those new tracking scores have now been inspected during this review; the original test scenes must no longer be described as wholly untouched by the team.

Remote branches were refreshed on November 26. The following work is published:

- [`scheduler-improved` at `29b846f`](https://github.com/gardenialiu2/point4d-adaptive-context/commit/29b846f974aff4360b9b4291376b5fcbda52a9c3) adds point speed, confidence drop, and overlap disagreement to the three confidence summaries, along with new fitted scheduler artifacts. Its saved selection file says the fit omitted the two supplementary training boundaries because matching saved tracks were unavailable: 118 total train/validation rows, rather than the completed 120-row label cohort.
- [New test results and README](https://github.com/gardenialiu2/point4d-adaptive-context/tree/scheduler-improved/results/test-2026-11-25) report four learned models plus fixed48 on the **first 1000 frames** of the three reserved scenes, single pass without warmup. `ani12_new_f` remains diagnostic-only. These are not full-video tests of the original frozen `linear-lambda-0.01` policy. The README says lambdas were frozen using validation-boundary errors, rather than our original full-rollout runtime-budget selector.
- [High-occlusion results and selection](https://github.com/gardenialiu2/point4d-adaptive-context/tree/scheduler-improved/results/occlusion-2026-11-26) report four models plus fixed48 on five scenes: `girl_egocentric`, `scene1_0129_ego`, `scene_carb_h_tables_ego1`, `kg_ego1`, and `kg_ego2`. The selection metadata labels their dataset split as train. Their status as held-out scheduler families needs verification against all fitting/development data, including aliases; a native dataset split alone does not settle that question. Results include both gains and regressions across scenes.
- [`scheduler-short-menu` at `b10aa10`](https://github.com/gardenialiu2/point4d-adaptive-context/commit/b10aa1031302f51afa4d86af3b9a976872ce6459) adds a configurable 32/48/64-only choice without refitting the six-output models. It inherits the results above. No separate short-menu outcome files were added in that commit, so do not label the inherited six-length results as short-menu results.

These summaries are published result claims. This GitHub review did not independently reconstruct their raw predictions, timings, scoring, or freeze chronology. The older `results/vivian-11-25/README.txt` still says test and occlusion were not run; the newer result directories supersede that statement for the six-feature experiment. Main's `docs/SCHEDULER_FINISH.md` is also an older plan and does not describe all work now completed on the separate branches.

### Proposed responsibilities

**Vivian owns the policy and interpretation.** Confirm which model/features/menu the next comparison concerns. Preserve the original validation result, the new six-feature experiment, and the short-menu ablation as separate versions. Record the intended runtime budget and selection procedure, and supply a validation-frozen policy/config with hashes. For a new variant, use validation rather than the now-observed test scores to choose model, lambda, or menu. Resolve the boundary-based versus full-rollout selection discrepancy before calling the new experiment compliant with the original budget objective.

**Gardenia owns execution and artifact verification.** First request or locate raw run archives, exact source/model/input hashes, hardware/timer records, freeze records, and backup/shutdown receipts for the new results. Check causal features, matching queries/frames, model versions, family separation, and the diagnostic designation. Combine the scheduler changes with the backup, timing, importer, and audit safeguards on an isolated branch; the two branches diverged, so simply switching branches is not a verified integration. Then identify actual missing runs. Do not repeat existing tests or occlusion runs merely because the earlier handoff said they were pending.

**Together, freeze the remaining comparison before renting.** If retaining the current published experiment, complete its provenance audit and report its 1000-frame and selection limitations. If testing a new short-menu or other variant, validate that variant on the original validation videos with matched fixed48 references, freeze the policy and budget, then evaluate the declared final comparison. Further development informed by the observed test results needs separate untouched scenes for a fresh held-out claim. A full-video continuation on the same scenes extends coverage but does not erase prior test exposure.

The minimum next task is this CPU/provenance consolidation, not another blind GPU batch. Full-video testing remains unreported for the new models, but whether it is needed depends on the final agreed experiment. No new instance was rented, code merged, model fitted, or tracking run launched by this GitHub review. The tasks above are a proposed shared plan, not a claim that Vivian has already agreed to a revised protocol.

## Original experiment status as of November 25

**Validation is complete; held-out test evaluation has not run. No learned setting met the original runtime budget, and adaptive improvement has not been established.** Results are backed up locally and on Google Drive. Thunder currently reports no instances. The restart snapshot remains available and has a separate storage charge.

The next decision is whether to finish with the original negative result, evaluate the already-frozen relaxed-budget policy on test, or develop an improved scheduler. No new GPU job, scheduler modification, retraining, or saved-data diagnosis is underway.

## What has been completed

The collector produces actual Point4D same-state labels for six candidate lengths: **32, 48, 64, 80, 96, and 128**. Collection used ten training videos and two validation videos, with ten valid decision examples per video. Each example saves an actual predicted incoming state, forks the six candidates independently from that state, and continues each branch with fixed48. All candidates are scored on identical later frames and query identities. This collection is different from a deployed scheduler rollout, which chooses a new length repeatedly throughout the video.

The final exports contain 100 training boundaries and 20 validation boundaries in each of two separate feature groups, `previous_accepted` and `standard_pass`. These are 120 independent boundary examples, not 240. Two original `ani18_new_f` boundaries had no valid scoring annotations; their attempts and costs were retained, and two documented replacement boundaries supply the final training count. The older training manifest and unsuffixed exports still describe 98 valid rows; use `previous_accepted-complete-100.json` and `standard_pass-complete-100.json` for the completed training export.

Vivian supplied four trained CPU models: `linear`, `mlp`, `history_mlp`, and `history_tree`. Her archive contains five lambda settings per model: 0, 0.001, 0.01, 0.05, and 0.1. Per her handoff, weights were fit once at lambda zero using only `previous_accepted` training rows. Lambda changes length selection, not the fitted weights. `standard_pass` and test videos were not used for training. The evaluation did not refit the supplied models.

All 20 settings now have full-video validation outcomes on both validation videos. The final stage reused 31 audited saved candidate/video pairs and completed 11 new rollouts: nine missing learned pairs and two fixed48 references. There were no new full-video warmups, automatic repeats, or failures. All historical attempts, including a failed CUDA attempt, remain retained.

## Validation result and selection rule

The external objective selects the lowest equal-video mean 3D error whose summed full-video runtime is within the declared multiple of matched fixed48 runtime. Peak memory is reported separately. The primary multiplier is 1.0; secondary multipliers 1.25 and 1.5 were frozen before any test scores.

- **Primary 1.0 times runtime:** no eligible learned setting; frozen primary choice is null.
- **Fastest by runtime ratio:** `history_tree-lambda-0.05`, 1.02748 times matched fixed48 runtime and 2.1122% higher mean error. It still fails the primary budget.
- **Frozen choice at both secondary budgets:** `scheduler-validation-grid/linear-lambda-0.01/policy.json`.
- **Secondary choice measurements:** mean video 3D EPE 11.831873 versus matched fixed48 11.858295, approximately 0.2228% lower. Total runtime 231.6926 versus 215.6448 seconds, or 1.07442 times fixed48. Peak allocated memory 29.7729 versus 14.5869 GiB.

This small validation error difference does not establish an adaptive improvement. There are only two validation videos and one selected observation per setting/video. Historical warmed candidates are paired with warmed references; new cold candidates are paired with cold references. Each pair matches device, inputs, queries, scoring, checkpoint, and audited execution sources. Different pairs can use different physical devices of the same hardware class. Each setting must use its own matched reference totals; do not replace them with a single pooled fixed48 number.

The supplied action rule minimizes predicted error plus lambda times a memory cost. Our external selection rule constrains actual whole-video runtime. This mismatch is a possible development issue, not a demonstrated cause of the result. A local memory penalty does not establish a lower whole-video peak or faster rollout. Lambda was not selected to manufacture mixed labels.

## Validation and test videos

Validation used full videos `ani1_new_f` (1439 frames) and `ani16_new_` (1515 frames), with frozen 32-query identities, 294 by 518 inputs, overlap 8, and seed zero.

The prepared original test inputs are:

- `dancingroom1_3rd2`: 3200 frames; validated input.
- `seminar_g110_0315_ego1`: 2540 frames; validated input.
- `ani12_new_f`: 1321 frames; **diagnostic-only**. Its original preparation failed the unchanged full-sequence projection check. Do not silently count it as a third validated primary test scene, replace it, or relax the threshold.

No test tracking scores have been computed or read. Annotation-based input registration is preparation, not model test evaluation. The original pilot families `r4_new_f` and `scene_d78_0318_3rd` remain excluded from scientific training/validation. Preserve the frozen family separation and source hashes.

## Remaining decisions and work

### Finish under the original runtime requirement

Report that no learned setting qualified at 1.0 times fixed48 runtime and retain fixed48. This conclusion needs no additional GPU experiment. It is a valid negative validation result; it is not a held-out comparison of a selected learned policy.

### Evaluate the frozen relaxed-budget policy

If the team adopts the secondary comparison, record that choice before opening any test tracking result. Evaluate only frozen `linear-lambda-0.01` and fixed48, using matched inputs and timing conditions. Across all three original inputs this is six single-pass rollouts, with `ani12_new_f` reported separately as diagnostic-only. No validation rerun or model refit is needed. If test runtime exceeds the chosen budget, report it and keep the frozen policy.

**The current `test-jobs` command intentionally refuses to generate jobs when the primary selection is null.** A secondary-budget execution needs an explicit protocol amendment and corresponding job/worker freeze validation support before rental. Do not edit the existing freeze to pretend a primary winner exists, or assume the old six-test-run command is ready for this case. Preserve the original freeze and link any new declaration to its hash.

### Diagnose or improve the scheduler

The proposed saved-data diagnosis has not started and is optional. It can begin on CPU with existing training/validation data:

1. Compare predicted candidate errors with actual same-state branch labels, grouped by scene family and length. Check ranking and calibration before assuming the predictor is useful.
2. Inspect measured pass costs, calls, overlap work, and runtime per advanced frame. Check how the chosen lengths affect full-video cost.
3. If justified, develop a chooser that accounts for runtime while initially keeping the trained error predictors. Retrain only if the diagnosis supports it. Use training/validation for development and freeze again before test evaluation.

No such diagnosis, runtime-aware chooser, or model repair is part of the completed validation result.

### Add the proposed high occlusion experiment

Vivian proposed listing about five highly occluded videos and possibly generating synthetic scenes. This is a proposed additional experiment; no final video list or synthetic dataset has been frozen, prepared, or run.

Declare the occlusion criterion, selection procedure, scene families, policies, and metrics before examining their scheduler outcomes. Preserve family separation from training/development data. Evaluate the same points and frames across policies, report all declared scenes and failures, and keep this targeted result separate from the original test result. If these scenes are used to improve the scheduler, treat them as development data and reserve separate scenes for a held-out claim. Ground-truth occlusion can define an offline evaluation subset; it must not become an unavailable inference feature. Any claimed benefit must include its runtime and memory cost.

## Causal features and audit requirements

Inference features are `confidence_median`, `confidence_lower_quantile`, and `low_confidence_fraction`. Current confidence comes from the most recently completed accepted chunk. History contains up to two strictly earlier accepted chunks, oldest first, each with its confidence summaries and the length actually executed. Preserve the model's padding and presence-mask convention.

The evaluation runner fixes the earlier duplicated-history slice from `[-2:]` to `[-3:-1]`. Never construct history from hindsight winners, future confidence, alternative-branch predictions, ground-truth visibility, or occlusion duration. Keep `previous_accepted` and `standard_pass` groups separate. Only actual Point4D runs justify `measured: true`; CPU synthetic checks and fitting alone are not evidence of improvement.

## Where to find the code and artifacts

Repository: `gardenialiu2/point4d-adaptive-context`. Collector branch: `part-a/scheduler-label-collector`. Evaluation branch: `part-a/scheduler-validation-runtime`. Measured evaluation runner: `3f42469e94e3374688fcc50a4bbf4943885e7446`; completed result report: `47f667c`. Later documentation commits do not change measured execution.

- [Shared download index](https://drive.google.com/file/d/1el6szVI2jr2BWxT3kpHT1yy_N68nIy_G/view): validation tables, full freeze, raw archives, checksums, and earlier reused results. These files were shared with `vivianhui@college.harvard.edu`.
- [Vivian model archive](https://drive.google.com/file/d/1QY0QqDiKAPi3DTzLdtwGx-TzzQYGC26N/view): unzip at repository root so `scheduler-validation-grid` sits next to `src`.
- [Result report](SCHEDULER_SINGLE_PASS_RESULTS.md), [20-setting CSV](../results/scheduler-single-pass-validation-20261125.csv), [40 per-video comparisons](../results/scheduler-single-pass-validation-per-video-20261125.csv), and [machine-readable summary](../results/scheduler-single-pass-result-20261125.json).
- [Single-pass protocol](SCHEDULER_SINGLE_PASS.md) supersedes the older repeated-run schedule in [execution instructions](SCHEDULER_VALIDATION_EXECUTION.md). Do not restart the obsolete 126-measurement grid.

Local Mac project root:

`/Users/gardenialiu/.codex/.chatgpt-projects/g-p-6aad8c2d381081919f41569e737c9eb4/point4d-integration-cost-aware`

Relative to that root:

- `outputs/scheduler-restart-20261124/split-results/`: training/validation label exports, including the completed 100-row training exports and replacement receipts.
- `outputs/scheduler-validation-20261124/`: earlier raw backups, input contracts, frozen study, and audited resume preparation.
- `outputs/scheduler-single-pass-20261125/`: completed controller status, verified raw backups, summaries, Drive receipts, and the final raw ZIP.

Our isolated evaluation worktree is `/tmp/point4d-scheduler-validation`; collector worktree is `/tmp/point4d-scheduler-labels`. The original shared checkout contains other work. Preserve it and all files under `sources/`, which are read-only. Git and Drive provide durable recovery if temporary worktrees disappear. Result bundles exclude source RGB datasets, model weights, and credentials; restore or re-download pinned inputs before new inference.

The final new-results ZIP has SHA256 `938f0752d71ce43e2897e2ba0e7e89ea754bf633926267198d8d6467b703f082`. Supplied model ZIP SHA256 is `e393a72362f258133d07a7f761bceb3f94b087be0dd715f2cf5dafbb0a9e67b5`. Verify archive/member checksums during recovery; do not treat saved absolute paths as valid on a new machine.

## Compute state and safe restart

Thunder was checked again while preparing this handoff and returned no instances. The task's final workers `hmne65rd` and `zj3el31v` were deleted after verified off-host backups. Estimated combined collection/evaluation spending is about $41.78, including approximately $1.91 for the final restart, excluding other agents and snapshot storage; this is not an invoice.

Snapshot `point4d-flight-resume-20261124`, ID `lS6yyEWWvd3M00dMRJf3`, is READY and requires at least 100 GB disk on restore. Storage is billed separately. It has not been deleted.

The completed execution used local Mac supervision with idle-sleep prevention. No cloud agent or GitHub Actions supervisor was deployed. Before another rental, finish CPU preparation, verify current access and instance ownership, establish durable backup acknowledgements and a shutdown controller, and preserve all failed attempts and costs. Never modify another agent's GPU. The user authorized automatic shutdown when finished and requested a spending alert above $50; do not ask again for routine shutdown. No extra inference is needed merely to deliver this handoff.

No branch has been merged into main. Do not upload credentials, datasets, or model weights to GitHub. This is an engineering handoff; students remain responsible for report drafts and the final interpretation.
