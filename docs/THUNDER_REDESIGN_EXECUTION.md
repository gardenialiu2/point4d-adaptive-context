# Gardenia's Point4D redesign: Thunder execution handoff

## Single-pass validation update (current)

Gardenia approved a single-pass validation screen in chat: one measured full-video run per configuration/video and no separate warm-up rollouts. The active batch is Vivian's 36 all-new-target no-r0 settings plus shared fixed48/fixed64 references on `ani1_new_f` (1,439 frames) and `ani16_new_` (1,515 frames): **76 measured runs total, zero warmups**. Retain the older 228-measurement / 228-warmup declaration as superseded preparation, not an active job. No repeat variability can be inferred from the screen. Each job loads a fresh model process; startup inside the execution window is included, while loading/input preparation remain separately recorded. Repeat shortlisted configurations later under a controlled warmup protocol.

Vivian's `scheduler-short-menu` commit `4648f9d21ee6f6e3c99c3bc98324efccc9b8273b` supplies all four refits and versioned contracts; the selected package uses 88 training rows after excluding r0. No new fitting or delivery from Vivian is required for this batch. Strict-feature integration uses four fixed48 bootstrap chunks before learned decisions; fixed64 starts with the common initial48. These integration details must accompany the launch approval and report.

CPU configuration/report checks do not verify a live host backup/deletion cycle. Paid validation remains unlaunched and unapproved; the existing $10 authorization is preparation-only. Fresh ordinary/heavy test preparation remains a later task, after human validation selection; no test scores have been opened.

Prepared November 29, 2026. This is the CS2883 Point4D project with Vivian. It is separate from the CS2881 Goal vs. Group A/C pilot. The task is to complete Gardenia's data preparation, collection, profiling, and eventual evaluation. Do not redo Vivian's existing feature extraction or model fitting merely because a data handoff was packaged.

## Message to give the execution agent

> Read `docs/THUNDER_REDESIGN_EXECUTION.md` on `docs/scheduler-redesign-20261129` in `gardenialiu2/point4d-adaptive-context`, then carry out Gardenia's work in order. Start with the repository, data, and access checks and complete the CPU preparation. Implement and test the mixed-history collector before renting a GPU. Prepare a concrete cost estimate and obtain a spending cap for this redesign before starting paid compute. Verify off-host backup and exact-instance deletion mechanisms before a paid launch. Do not use or stop another project's instance. Preserve Vivian's existing work and paper TODOs. Report measured results separately from plans and synthetic checks. Continue independent preparation if a later stage needs Vivian's artifacts.

## Current facts and limits

| Item | Verified state at handoff |
|---|---|
| Repository | Private `gardenialiu2/point4d-adaptive-context` |
| Plan / data documentation | `docs/scheduler-redesign-20261129`; read `docs/SCHEDULER_REDESIGN_PLAN.md`, `docs/SCHEDULER_DATA_HANDOFF.md`, and `docs/GARDENIA_COHORT_PREP.md` |
| Plan branch before this document | `7d05a35a235bc362452f47f52fbe806a14b68d20` |
| Six-length collector integration | `integration/six-length-cpu`, pinned commit `f3ffd64ef35770ccc432a02b7be6ca56ec6a2207` |
| Vivian's earlier six-feature models | `scheduler-improved`, pinned commit `29b846f974aff4360b9b4291376b5fcbda52a9c3` |
| Existing rollout/profiling tooling | `part-a/scheduler-validation-runtime`, pinned commit `6511307fb5828c2af1e964c7a1e108b175b03233`; inspect before reusing |
| G1 existing-data audit | Complete: 122 saved attempts audited, including original 98 usable training decisions, two replacements, 20 validation decisions, and two original delayed-window-unscorable attempts |
| G2 exposure register | Started: 29 known sequence IDs in `results/cohort-prep-20261129/known_exposures.json`. It is incomplete and is not a frozen new cohort |
| Mixed-history implementation / GPU runs | Not completed or launched by this chat |
| Redesigned frozen policy files | Not found in the inspected branches. Earlier model files are not proof that the redesign is complete |
| Thunder access in this chat | No callable Thunder connector; no `tnr`/`thunder` executable found on PATH; shell could not resolve Hugging Face. Another agent must verify its own tools and network |
| Browser observation | Console was authenticated and showed one running RTX A6000, instance ID 0 / name `j06d9c9h`, at $0.35/hour. Ownership was not established. This is a historical observation, not authorization to use or delete it |
| Laptop storage | About 4.6 GB free. Do not download full dataset archives to this laptop |
| Spending authorization | No new spending cap has been recorded for this redesign. Earlier sweep or other-project budgets do not transfer |

Refresh live branch heads and Thunder inventory. A local worktree was created at `/Users/gardenialiu/.codex/.chatgpt-projects/g-p-6aad8c2d381081919f41569e737c9eb4/point4d-redesign-execution`, on local branch `gardenia/redesign-execution-20261129`, starting from the six-length integration commit above. The collector has not been modified for mixed histories. Preserve existing edits in every checkout. Files under the project `sources/` directory are read-only.

## Current scope override

Gardenia has deferred mixed-history collection and its matched extra-data control, and removed automatic 1.0×/1.25×/1.5× runtime selection. Reuse existing data and pushed model fits, validate supplied policies against fixed48, and report accuracy/runtime for Gardenia/Vivian to choose on validation. Preserve all old code/results. The optional collector section below does not authorize new collection. Rental spending caps, ownership checks, backups and exact-instance deletion controls remain required.

## Ownership and experiment contract

Gardenia owns scene inventories, input preparation, collection, GPU operation, runtime measurement, audits, and figures. Vivian owns scorer/feature definitions, model fitting, the runtime-aware chooser, occlusion analysis definitions, and frozen policies. Do not send messages to Vivian without Gardenia's explicit instruction. Record concrete missing artifacts in a handoff file instead.

Fixed settings: frozen Point4D; six candidate lengths **32, 48, 64, 80, 96, 128**; overlap **8**; input height/width **294 × 518**; **32 matched queries**; first chunk **48**; initial temporal sampling **stride 1**. A training row is one saved decision state with six candidate outcomes, not one video or one frame.

Features use only completed accepted chunks. Ground truth and visibility are allowed for offline query selection, cohort construction, labels, and evaluation. They must not enter the deployed scheduler. Keep runtime, peak allocated memory, and peak reserved memory as separate measurements.

## 1. Restore the existing material and choose the training version

Download the [portable CPU handoff](https://drive.google.com/file/d/1TZlUx4fex_aF2IspaUe7ekt0s3g1W1iH/view). Expected size **7,618,253 bytes**; SHA-256:

`79bd1a32a1f00bbf90f31c861200145d1fffdcb2a3432599a2c61d43cfc8f75c`

Unzip it into a fresh directory and run `python3 smoke_check.py` with NumPy installed. It contains a real boundary with all six candidate tracks, completed-prefix passes, annotations, hashes, and old/new scoring-window calculations. It also contains `index.json`, `index.csv`, `versions.json`, and `download_sources.json` for the full saved outputs.

- [Training archives and replacements](https://drive.google.com/drive/folders/1y-qzyYJwl--Nc5ziA-5AKb0AO7spk7ab)
- [Validation archives](https://drive.google.com/drive/folders/1vizfjKOBzChkKSXVsPTSdWp19zbL6Qb7)

Vivian's access was verified. Match raw archives using hashes and state/run IDs, not obsolete absolute paths. Verify outer and inner archive hashes before use. On a space-constrained machine, start with the small sample; restore bulk data on suitable remote storage.

The cohort choices are distinct:

| Version | Training rows | Use |
|---|---:|---|
| Original usable collection | 98 | Historical export reproduction and the plan's first paired target comparison |
| Completed replacement collection | 100 | Same 98 plus `ani18_new_f` boundaries 15 and 17; both old and new targets can use the same 100 |
| Original scheduled attempts under all-new scoring | 100 | Same 98 plus original boundaries 18 and 20; these two have no delayed-window targets and cannot join a paired old/new comparison |

Record one exact row list before fitting. The default first comparison in the committed plan remains the original 98; Gardenia has also been advised that the completed replacement 100 is suitable for new comparisons if both methods use those same 100. Do not silently switch Vivian's active cohort or combine the 98-row and 100-row exports. Confirm her selected row hashes before producing replacement training inputs.

Why exclusions differ: original boundaries 18 and 20 completed inference, but delayed scoring starts at frames 848 and 928 while the last valid annotation is frame 821. They had no delayed labels. Replacement boundaries 15 and 17 were collected earlier in the clip. Vivian's earlier `results/vivian-11-25/lambda_selection.json` separately says those replacements lacked matching tracks at that time. G1 now provides both. Do not equate these two exclusion stages or infer an actual historical model's training count solely from an export.

Vivian already extracted the additional motion/confidence/disagreement features and fitted four models in the earlier experiment. Reuse verified feature rows when state IDs and definitions match. Recompute error labels only because the target interval changes; extract features for missing fields, revised definitions, or new mixed-history states. The portable old exports themselves contain only the original confidence summaries.

## 2. Finish G2: construct family-disjoint cohorts before tracking

Start from the exposure register, then inspect the full prior record set. An unlisted video is not automatically fresh. Record canonical scene-family aliases and group related camera views before assigning splits. Keep annotation-only inspection and prior tracking/evaluation exposure in separate fields.

Exclude the development families `r4_new_f` and `scene_d78_0318_3rd`, all existing scheduler training/validation families, the earlier five-scene sweep families, original reserved/diagnostic families, and known stress families from fresh tests. Existing training families remain eligible for training-only collection.

The five already evaluated occlusion stress clips are `girl_egocentric`, `scene1_0129_ego`, `scene_carb_h_tables_ego1`, `kg_ego1`, and `kg_ego2`. Preserve them as regression/stress examples. Conservatively group the two `kg` views until metadata resolves their relationship. Do not present them as five fresh independent test families.

Targets from the plan:

- Five fresh ordinary test families, first 1,000 frames.
- Five fresh heavily occluded test families, full videos; optionally also report first-1,000-frame results.
- Five separate new validation families: three ordinary, two occlusion-heavy.
- Existing scheduler training pool, with four training videos chosen for the initial mixed-history collection: two ordinary and two relatively occlusion-heavy within training.

There is a cached 15-sequence official-validation inventory at `point4d-integration-cost-aware/outputs/five-scene-lifecycle/verified-backup/outputs/five-scene-setup/inventory.json`. Most entries belong to previously used families. It cannot be assumed to supply all 15 new validation/test families. Inventory the broader available dataset rather than recycling exposed videos to meet the count. The saved dataset revision is `aharley/pointodyssey@4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb`; recover verified archive identities from existing records. Check any additional source/split explicitly.

For heavy ranking, use the same 32 deterministically selected initially valid/visible queries that will be evaluated. Rank by descending median valid-but-hidden fraction, then descending median longest valid occlusion run, then canonical video ID. Record query IDs, temporal extent, eligibility failures, and replacement order before opening new tracking scores. `scripts/score_occlusion.py` on Vivian's pinned branch supplies the underlying ranking quantities, but currently scores all eligible annotation points; adapt or wrap it to score the frozen evaluation queries. Coordinate metric definitions through Vivian's versioned contract. Do not tune these using test outcomes.

Run the importer and input bridge checks: rigid camera extrinsics, coordinate convention, initial-query reprojection and sequence p95 at the declared 2 px tolerance, finite coordinates, exact frame/query IDs, readable RGB frames, model dimensions, and full candidate fit. Use the existing importer; do not weaken calibration checks to make a clip pass. Keep failures and follow the predeclared replacement order. Preserve source and prepared-input hashes. Record backbone-training exposure separately from scheduler split isolation.

Deliver `candidate_inventory.json`, `family_aliases.json`, `exposure_audit.json`, query/input preparation receipts, and a frozen `cohorts.json`. Record shortages honestly; no final cohort is frozen in this handoff.

## 3. Deferred optional G3: mixed histories using the existing collector

Not part of the current execution batch. Preserve the implementation and declarations; do not collect these rows unless explicitly resumed.

Start from the six-length integration commit, not `main` or Vivian's old `collect_triples.py`: those inspected versions still expose the legacy three-length collector. Bring in plan documentation separately. Work on an isolated execution branch, preserve old contracts/results, and record every source commit and change.

Relevant integration files are `scripts/collect_triples.py`, `src/adaptive_point4d/triple_runner.py`, `src/adaptive_point4d/handoff.py`, and `tests/test_triple_runner.py`. The integration already supports explicit v0.3 six-length contracts, raw pass journaling, and saving an incoming state. It still computes a fixed-48 prefix using `prefix_chunks`; mixed-prefix collection is **not implemented**. Extend this collector rather than creating an unrelated tracking implementation.

Implement these prefix policies after the fixed initial 48-frame chunk:

1. Fixed 32.
2. Fixed 64.
3. A seeded schedule over all six lengths, independent of ground truth and outcomes.

Freeze the seed, generator/version, actual length sequence, and one consistent schedule per video/policy before collection. Use the same history up to each sampled state, rather than restarting a different random schedule for every target. Preserve fixed-48 histories as the historical control.

For each of the four chosen training videos and each policy, target elapsed-frame positions 200, 400, 600, and 800. Define the elapsed-frame convention explicitly; recommended convention is `first_unprocessed_model_index >= target` for a zero-based model timeline. Select the first accepted state meeting the target after at least three completed chunks, with the full longest candidate fitting. Export exact model and source boundaries instead of assuming policies land on the same frame. Predeclare how duplicate achieved states are handled; never count one state twice. Log ineligible targets without outcome-based replacements.

For a prefix ending at model frame `p`:

- Candidate starts at `p - 7`, retaining eight overlap frames.
- New frames begin at `p + 1`; the primary all-new scoring interval is `p + 1` through the common endpoint.
- Legacy delayed scoring starts at `candidate_start + 128`.
- Run each candidate once, then continue at fixed 48 with overlap 8 to the same endpoint. Continuation boundaries need not align across candidates. Only the final continuation may be truncated.

Use one immutable predicted incoming state for all six branches. Preserve trajectories, confidence, appearance state, transforms, overlap geometry, session identity, frame/query IDs, and raw completed-prefix outputs. No ground-truth reset. Keep the actual accepted current chunk and two earlier chunks, their lengths, and explicit missing-history masks. Prefix passes needed to compute overlap disagreement must remain available. Log state and file hashes before branching, costs before serialization, and every failed attempt.

Initial target: **4 videos × 3 policies × 4 states = 48 boundaries, 288 candidate branches**, plus shared prefixes and continuation calls. The paired extra-data control may require up to **48 additional fixed-48 states**, hence up to **96 new boundaries / 576 branches** in total. Remove duplicates against original state IDs and freeze matched sampling before seeing errors. Price both stages. If a matched-size control cannot be produced, report the combined effect of extra data and history diversity.

Meaningful CPU checks before renting: all six lengths receive identical incoming state IDs; branch reordering leaves tracks unchanged; arrays/state do not alias or mutate the shared prefix; frame coverage has no gaps; all-new scoring excludes processed overlap; strided/source mappings are correct or explicitly rejected; terminal candidates are rejected while final continuation truncation works; prefix lengths/history fields reflect actual execution; incomplete/missing feature fields are explicit. Preserve v0.2 behavior. Run the relevant existing runner/handoff/contract tests and new tests for these behaviors.

Deliver a dry-run job declaration, exact six-branch call counts, source/tests receipt, and one CPU synthetic state-isolation example marked unmeasured. Synthetic success does not replace the real GPU gate.

## 4. Prepare G5 before any paid launch

Verify the actual agent can authenticate to Thunder, list instances, connect to a task-owned host, download pinned inputs/weights, and reach off-host backup storage. Do not change security policy or bypass approval restrictions. The browser console being logged in does not establish shell/API/SSH access.

Verify the pinned Point4D source/checkpoint hash, CUDA/software stack, GPU memory, free disk, source RGB restoration, and input hashes. Historical backups may contain result tracks but omit RGB and weights. The historical snapshot `point4d-flight-resume-20261124` / `lS6yyEWWvd3M00dMRJf3` was recorded ready on November 24; verify current existence, contents, access, and storage cost before relying on it.

Maintain a task ownership record containing account/workspace, immutable instance UUID, displayed ID, creation time, task tag, GPU, and host. Match the immutable identity before stop/delete; numeric ID 0 alone is unsafe. Do not use, modify, or stop the observed `j06d9c9h` instance unless ownership is explicitly established for this Point4D task.

Produce a cost estimate from declared call counts and preserved timing evidence, including provisioning, downloads, prefix replay/reuse, continuation, warmup, repetition, backup, failure allowance, and deletion reserve. The first real boundary supplies a timing gate; recompute the forecast and stop expansion if it exceeds the approved cap. A new spending cap for this redesign is required before rental. Ask Gardenia only after presenting the concrete plan and estimate. Never reuse another project's budget or treat “all the time in the world” as unlimited spending approval.

Before collection, demonstrate a new off-host backup round trip with byte/hash verification and durable acknowledgement, plus a tested deletion/watchdog mechanism with exact-instance checks. Delete only task-owned resources. Use a hard deadline and spending/time stop margin. Ensure the controller can preserve failure records, back up, and delete on failure; do not rely on an agent remaining awake or a laptop staying connected. If reliable autonomous lifecycle control is unavailable, resolve that before launching. Preserve all attempts and avoid overwriting failed run directories.

Then run **one real six-branch training boundary**. Audit incoming-state isolation, query/frame coverage, raw passes, measured costs, CPU rescoring compatibility, backup acknowledgement, and updated total price. Expand only after these pass within the recorded cap. Obtain an updated cap before any expansion that exceeds it.

## 5. G4: profile and run frozen policies after collection

Candidate measurements alone can proceed before a learned policy exists. Record chunk seconds divided by new frames (`length - 8`) for full noninitial chunks, raw seconds, candidate-plus-fixed48-continuation time, maximum allocated/reserved memory, and callback/serialization/feature overhead separately. Initial and terminal chunks use their actual number of new frames. Peak memory is a feasibility constraint, not a runtime proxy.

Full learned-policy runs require Vivian's versioned scorer/extractor, fitted model files, chooser configuration, cost estimator/coefficient grid, memory feasibility limit, and loader. Record exact hashes and declared training rows. Earlier six-feature model files are preserved historical controls, not automatically the redesigned policies. Do not select coefficients or refit models on Vivian's behalf.

Run matched full-video validation with fixed 48 and proposed policies through one runner. Include feature extraction and decision overhead in policy wall time; report loading/preparation separately. The plan calls for three measured repetitions under one declared warmup protocol and consistent hardware/software/inputs. Retain all failed/OOM attempts and run-to-run spread. Do not mix device timings without a matched reference on each physical GPU.

Gardenia and Vivian select their desired accuracy/runtime tradeoff on validation. Report equal-video EPE and matched runtime ratios without automatic 1.0×/1.25×/1.5× eligibility rules. Fixed48 remains a reference; agents do not pick lambda or a winner. Preserve frozen V0 and run matched old/new target controls, then cost controls, history controls are deferred. Do not choose a coefficient merely to produce varied lengths.

Commit the policy/selection receipt and cohort freeze before opening any fresh test tracking score. Then run the frozen policies, fixed 32/48/64/80/96/128, and a seeded random-length baseline with distribution fixed in advance. Use the same points and implementation. Report infeasible lengths, measured runtime ratios, and actual test costs without retuning.

Use first 1,000 frames for ordinary tests; full clips for heavy tests and known stress regression, recording durations and keeping cohort means separate. Apply Vivian's frozen visible/occluded and reappearance metrics; the plan proposes first-eight-valid-frame post-reappearance error and duration bins 0, 1–32, 33–64, 65–128, >128. Definitions need to be frozen before new outcomes, including invalid gaps and truncated events. A long hidden interval alone does not prove that a longer candidate contains a reappearance.

## 6. G6: results, paper, and completion receipt

Deliver per-video accuracy/runtime/memory tables; matched-reference ratios; accuracy-versus-runtime plots; actual chunk-choice timelines; length distributions; occlusion/reappearance breakdowns; one improvement and one failure example selected with a recorded rule; complete source/model/input/state/scorer hashes; and a retained failure log. Use family/video-level uncertainty where possible. Keep hindsight branch diagnostics separate from deployed-policy results.

Update only Gardenia-owned paper prose, in **red**. Preserve every `TODO Vivian`. Do not insert hypothetical redesign gains or present CPU label diagnostics as measured improvements from retraining. Do not merge or overwrite Vivian's branches without an explicit integration plan.

Final receipt must distinguish completed CPU prep, real collected boundaries, validation completed, policies frozen, fresh tests completed, and remaining dependencies. Include durable backup URLs/checksums, measured spend estimate scope, exact-instance deletion evidence, and a refreshed instance inventory. Do not claim the whole project is finished while fitting, policy freeze, tests, backup, or shutdown remain open.

## If execution is blocked

Continue every independent CPU task. Commit code, tests, inventories, and the exact runnable commands. State the specific blocker: missing source annotations/RGB, failed Thunder authentication/SSH/network, insufficient storage, missing cap, or missing Vivian policy contract. Do not fabricate cohorts, GPU results, backup success, ownership, or deletion. Ask for the minimum concrete item needed after preparation is reviewable.
