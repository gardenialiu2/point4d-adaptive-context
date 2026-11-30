# Scheduler redesign: Gardenia and Vivian

## Single-pass validation update (current)

Gardenia approved a single-pass validation screen in chat: one measured full-video run per configuration/video and no separate warm-up rollouts. The active batch is Vivian's 36 all-new-target no-r0 settings plus shared fixed48/fixed64 references on `ani1_new_f` (1,439 frames) and `ani16_new_` (1,515 frames): **76 measured runs total, zero warmups**. Retain the older 228-measurement / 228-warmup declaration as superseded preparation, not an active job. No repeat variability can be inferred from the screen. Each job loads a fresh model process; startup inside the execution window is included, while loading/input preparation remain separately recorded. Repeat shortlisted configurations later under a controlled warmup protocol.

Vivian's `scheduler-short-menu` commit `4648f9d21ee6f6e3c99c3bc98324efccc9b8273b` supplies all four refits and versioned contracts; the selected package uses 88 training rows after excluding r0. No new fitting or delivery from Vivian is required for this batch. Strict-feature integration uses four fixed48 bootstrap chunks before learned decisions; fixed64 starts with the common initial48. These integration details must accompany the launch approval and report.

CPU configuration/report checks do not verify a live host backup/deletion cycle. Paid validation remains unlaunched and unapproved; the existing $10 authorization is preparation-only. Fresh ordinary/heavy test preparation remains a later task, after human validation selection; no test scores have been opened.

Updated November 29, 2026. Status: scoring-window pilot and G1 saved-data audit/handoff complete; redesigned fitting and GPU phases remain open. Owners are Gardenia (tracking/data execution) and Vivian (scoring/features/models). Neither person is assigned the other's existing paper TODOs.

## Current scope update

Gardenia has removed automatic 1.0×/1.25×/1.5× runtime-budget selection. Report accuracy and measured runtime; Gardenia and Vivian choose the tradeoff on validation and freeze it before fresh tests. A modest slowdown is allowed; no numerical slowdown threshold is inferred. Mixed-history collection and the matched extra-data control are deferred, not prerequisites. Reuse saved tracking data and Vivian's pushed refits. Historical collector code and declarations remain available but are not active jobs. Cloud spending authorization and recovery controls remain separate requirements.

## What we want to establish

Does choosing chunk lengths improve full-video 3D tracking accuracy, including when points remain hidden for a long time, and what measured runtime tradeoff accompanies it?

Use all new frames after a decision as the primary training target. Compare a runtime-aware chooser with the existing memory-penalized chooser. Mixed-history augmentation is deferred; retain its design as optional follow-up using training/validation evidence only. Keep Point4D frozen, the eight-frame overlap, 294-by-518 inputs, 32 matched queries, and the six-length menu (32, 48, 64, 80, 96, 128) fixed unless an explicitly versioned ablation changes one of these.

These changes are hypotheses to test, not improvements already established by the pilot. Preserve every old model, score, split, and protocol as a historical version.

## Start here: separate responsibilities

### Gardenia

- [x] **G1 — Package the saved data.** Audited all 122 saved decisions: original 98 training rows, two later replacements, 20 validation rows, and two original unscorable attempts. Delivered the [CPU handoff and cohort guide](SCHEDULER_DATA_HANDOFF.md), checksummed source index, raw download links, and a runnable real six-candidate example. Vivian's access to the shared files is verified. The original 98 and completed 100 remain explicitly versioned.
- [ ] **G2 — Prepare the expanded cohorts (started).** The [initial exposure register](../results/cohort-prep-20261129/known_exposures.json) records previously used/inspected clips and conservative family exclusions; it is not a final selection.  Produce family-disjoint training/validation/fresh ordinary-test/fresh heavy-occlusion-test manifests. Record which videos and camera views have already been inspected or evaluated. Prepare queries, frame mappings, and input checks; keep related views in the same family.
- [ ] **G3 — Deferred: mixed-length histories (optional follow-up).** Implement immutable-state collection under the three prefix policies below, using Vivian's scoring/feature contract. Export six candidate branches, completed-chunk signals, and measured costs from each saved state.
- [ ] **G4 — Profile and run full policies.** Measure candidate costs, integrate Vivian's frozen policies, then run matched validation and final evaluation through one runner. Include feature/decision overhead in policy runtime. Run the required state-isolation and frame-coverage checks before expanding a batch.
- [ ] **G5 — Own compute and recovery.** Verify GPU access, RGB data, checkpoint, disk, and code versions; estimate the job cost from a real timing gate; record a new total spending cap before renting compute. Use task-specific instance ownership, off-host verified backups, a watchdog, and automatic deletion. Never stop another project's instance. Retain failed attempts and costs.
- [ ] **G6 — Audit and present.** Check prediction coverage and provenance, assemble per-video accuracy/cost tables, chunk-choice timelines, accuracy-versus-runtime plots, and qualitative failures. Update Gardenia-owned paper prose in red only after the results are verified.

### Vivian

- [ ] **V1 — Freeze the scorer and target.** Implement the all-new-frame labels, retain delayed labels, and specify validity masks, scale alignment, missing predictions, overlap stitching, and terminal handling. Deliver a versioned CPU scoring command and a small golden example.
- [ ] **V2 — Freeze the six-feature contract.** Use median confidence, confidence lower quartile, low-confidence fraction, median speed, confidence drop, and overlap disagreement. Define units, aggregation, two-chunk history order, missing-history masks, normalization, and selected-length fields. Fit preprocessing on training data only. Deliver one extractor used by collection and deployment.
- [ ] **V3 — Refit all four models.** Train linear, current-chunk MLP, history MLP, and history tree on the declared rows. Reuse the pushed scoring-target fits; run additional cost settings only as requested by Gardenia/Vivian. The history-distribution ablation is deferred. Keep fitting settings/seeds matched within each comparison.
- [ ] **V4 — Implement the runtime-aware chooser.** Keep predicted tracking error and measured/predicted runtime separate. Evaluate a runtime penalty with a memory feasibility limit; retain the existing memory penalty and a zero-penalty setting as controls. Report full-video validation accuracy/runtime for the supplied configurations. Gardenia/Vivian select settings; no automatic runtime qualification rule applies.
- [ ] **V5 — Own occlusion analysis.** Freeze the annotation-only ranking and event metrics before new outcomes are inspected. Define occlusion-duration bins, unique reappearance events, post-reappearance scoring, and whether a longer candidate actually includes a reappearance. Supply these definitions to Gardenia for collection/analysis.
- [ ] **V6 — Deliver frozen policies and interpretation.** Provide model files, feature/scorer versions, selected cost coefficients, allowed lengths, memory limit, source hashes, and a working loader. Write the model/validation/occlusion interpretation and resolve Vivian-owned paper TODOs.

### Joint handoffs

| Gate | Gardenia supplies | Vivian supplies | Done when |
|---|---|---|---|
| A: saved-data ablation | G1 data index and checksummed outputs | V1 scorer, V2 extractor, V3 matched fits | Original labels reproduce and both targets use identical boundary/query sets |
| B: deferred optional mixed-history collection | G2 training manifests, G3 runner, cost gate | Feature/history schema and label contract | One real six-branch example passes scorer and state-isolation checks |
| C: policy validation | G4 matched repeated rollouts | V4 configurations and selection receipt | All candidates have complete audited validation records |
| D: fresh testing | Frozen ordinary/heavy manifests and runner | Frozen V6 policies and V5 metrics | Freeze committed before any new test tracking score is opened |
| E: paper | G6 figures, costs, provenance | Model and occlusion interpretation | Both verify that claims match the final version's results |

## What is already available

- The [completed G1 handoff](SCHEDULER_DATA_HANDOFF.md) includes all **98 original usable training decisions, two replacement decisions, 20 validation decisions, and two original unscorable attempts**. The original training plan was 10 videos × 10 decisions = 100; two late decisions in `ani18_new_f` had no valid annotations in their delayed scoring windows. Earlier replacement boundaries 15 and 17 yield a usable 100-row export, with the original 98 unchanged. The two excluded attempts become scorable under the all-new target, but cannot join a paired delayed/all-new comparison. Saved tracks and ground truth support CPU rescoring without new Point4D inference. An export alone does not establish which rows trained the historical model.
- The [completed pilot](SCORING_WINDOW_PILOT.md) compared all 20 original validation decisions from two videos. Including all new frames changed the hindsight-best length at 4/20 boundaries. Mean hindsight regret of the original winner was 0.0100 m; maximum was 0.1418 m. Holding the original scale fixed reduced mean regret to 0.0037 m. These are label diagnostics, not retrained-policy results.
- The pilot's memory/runtime check found that 32 had the lowest candidate peak memory at 20/20 boundaries, while 48 had the lowest candidate time per new frame at 20/20. A memory penalty is therefore not an exact runtime objective.
- The current six-feature implementation is on [`scheduler-improved`](https://github.com/gardenialiu2/point4d-adaptive-context/tree/29b846f974aff4360b9b4291376b5fcbda52a9c3), including `src/adaptive_point4d/scheduler.py`. Main and the locally inspected label exports still contain older three-feature assumptions. Reconcile these versions before fitting.
- In particular, the newer code can silently fill missing motion/disagreement fields with zero. For this experiment, require measured fields and explicit missingness: an omitted feature must not silently masquerade as a measured zero. Update the stale feature/training documentation too.
- [COST_OBJECTIVE.md](COST_OBJECTIVE.md) preserves an earlier automatic runtime-budget protocol. Its numeric qualification/selection rules are superseded for this redesign. Retain matched timing/provenance checks, and report the measured tradeoff for human selection.
- Live GPU access, restored RGB/checkpoint availability, the fresh cohort, and a new spending cap are **not yet verified for this redesign**. The CPU work can start immediately. This plan does not launch paid compute.

## Execution order and controlled comparisons

| Version | Training target | Training states | Local choice cost | Purpose |
|---|---|---|---|---|
| V0 | Existing delayed interval | Existing fixed-48 prefixes | Existing peak-memory penalty | Preserve/reproduce the current method |
| V1 | All new frames | Same original boundaries as V0 | Same memory penalty | Isolate the training-target change |
| V2 | All new frames | Same boundaries as V1 | Runtime cost + memory limit | Isolate the cost-objective change |
| V3 (deferred) | All new frames | Expanded mixed-length histories | Same runtime chooser as V2 | Optional later history-distribution ablation |

Keep the model type, features, fitting settings, scorer, and candidate menu matched in each adjacent comparison. Preserve the original frozen V0 artifacts; use a separately named old-target refit as the matched control when needed. If V3 is explicitly resumed, compare V2 versus V3 on the same untouched validation cohort. Include a fixed-48-only augmentation with the same added row count as the mixed-history augmentation to distinguish history diversity from a simple increase in data. Report the combined effect if a matched-size control cannot be collected. Include zero-cost-penalty settings in validation; do not force mixed actions or reject constant choices merely to make the schedule look adaptive.

### Phase 1: CPU-only labels and fitting

Gardenia provides G1; Vivian runs V1–V3 tasks that do not require new trajectories. Her prior six-feature extraction and four-model fitting already exist on `scheduler-improved`; reuse verified feature rows when boundary/state identities and the feature contract match. Re-extract only missing/revised fields or new states. Recompute labels because the scoring interval changes, then refit the matched models; do not repeat completed work merely because the data were repackaged. Recompute targets from saved tracks on identical query/frame masks. Recover the six features from actual raw completed chunks, not from alternative candidates, future continuation, ground truth, or hindsight winners. Use the original 98 training and 20 validation boundaries for the first paired comparison. Do not silently substitute the completed-100 export.

For a prefix ending at frame 167, the new target scores **168–999**; the old target scores **288–999**. Every candidate uses the same interval within a comparison. The all-new target excludes previously processed overlap frames. Each label still assumes one candidate action followed by fixed-48 continuation; it is a surrogate for repeated adaptive decisions, so full-policy validation remains necessary.

Freeze one primary scale-alignment convention before fitting. Keep the original per-scoring-set alignment for the first isolated target ablation, and repeat the pilot's fixed-scale control as a diagnostic. A different global calibration rule is a separate ablation, not an unannounced scoring change. Report missing/nonfinite predictions explicitly rather than comparing different surviving subsets.

### Phase 2: deferred optional mixed-history collection

This phase and its extra fixed48 control are outside the current execution scope. Do not launch these jobs or include their cost in the active validation/test batch.

Initial collection target: **four training videos × three prefix policies × four sampled states = 48 additional boundaries**, with six next-length branches per boundary (288 branches, plus shared prefixes). Use two ordinary and two occlusion-heavy training videos selected from the declared training pool; no validation or test video supplies training states.

For the matched-size augmentation control, budget up to 48 additional fixed-48-prefix states (another 288 branches), removing duplicate state IDs against the original collection. Declare the replacement/sample list before errors are inspected. Thus the full mixed-history-versus-extra-data comparison can require up to 96 new boundaries and 576 branches, not just the initial 48-boundary pilot. Profile and price both stages explicitly before the paid launch.

Prefix policies: fixed 32, fixed 64, and a seeded mixed-length schedule across the six-length menu. Existing fixed-48 prefixes remain the control. The mixed schedule must not use future annotations or error outcomes. Select the first valid boundary at/after elapsed-frame targets 200, 400, 600, and 800, after at least three completed chunks and only when the longest candidate fits. Record exact achieved boundaries and any predetermined ineligibility; do not choose states by observed errors.

Keep the actual two preceding accepted chunks, their lengths, and presence masks. First prove one real boundary can be cloned without aliasing, each branch receives the same incoming state, no ground-truth reset occurs, and all candidates cover the declared scoring interval. Only then expand to 48 boundaries. If validation later shows a large remaining distribution mismatch, a further training-only policy-generated round is an explicitly versioned extension.

### Phase 3: runtime-aware validation

A candidate's absolute chunk time is not comparable by itself because lengths advance different numbers of new frames. Profile time per new frame, `chunk_seconds / (length - 8)`, and retain the actual candidate-plus-fixed48-continuation runtime to the common endpoint. Vivian can use the latter as an action-cost surrogate, or a documented estimator derived only from training/profiling data. Validate predictions on real rollouts because future adaptive actions differ from fixed-48 continuation.

Report equal-video mean full-video EPE, measured runtime ratios against matched fixed48, and memory/failures for each supplied configuration. Gardenia and Vivian choose the desired accuracy/runtime tradeoff on validation. There is no automatic 1.0×/1.25×/1.5× qualification or rejection threshold. Preserve frozen V0 and fixed48 as references; agents do not choose lambda or a winner. For the first V0/V1 target comparison, also show matched fits at fixed legacy cost coefficients to isolate the label effect. Select coefficients for new operating points on validation only, recording each grid before evaluating it. Use a consistent memory feasibility limit, including the initial 48-frame chunk and full execution overhead; a mean chunk peak is not a capacity guarantee.

Measure three repetitions under the same declared warmup, GPU model/software, runner, callback settings, resolution, frames, queries, and seeds. Use the same policy-wall-time scope including extraction, decisions, and all attempted tracking passes; report loading/preparation separately. Report median time, run-to-run spread, maximum allocated/reserved memory, failures/OOMs, and actual test-time budget violations. Do not select policies using validation MSE alone or the old rule of choosing the first lambda that creates multiple labels.

## Heavily occluded videos

### Preserve the existing five as a regression/stress cohort

The following already have recorded outcomes on `scheduler-improved`; they are not new held-out examples:

| Video | Source status | Use in the redesign |
|---|---|---|
| `girl_egocentric` | Official train split in saved selection | Full-video regression/stress comparison |
| `scene1_0129_ego` | Official train split in saved selection | Full-video regression/stress comparison |
| `scene_carb_h_tables_ego1` | Official train split in saved selection | Full-video regression/stress comparison |
| `kg_ego1` | Official train split in saved selection | Full-video regression/stress comparison |
| `kg_ego2` | Official train split in saved selection | Full-video regression/stress comparison |

Sources: [selection](https://github.com/gardenialiu2/point4d-adaptive-context/blob/29b846f974aff4360b9b4291376b5fcbda52a9c3/results/occlusion-2026-11-26/selection.json) and [results](https://github.com/gardenialiu2/point4d-adaptive-context/blob/29b846f974aff4360b9b4291376b5fcbda52a9c3/results/occlusion-2026-11-26/summary.json). If a known stress video is later used for model development, label it development; do not present it as independent test evidence. Verify related views such as the two `kg` clips before assigning scene families. The saved rejection cases stay documented, with no outcome-based replacements.

### Add a fresh heavy-occlusion test cohort

Gardenia prepares a candidate inventory; Vivian freezes the selection script. Target five previously unexamined heavy-occlusion scene families and five fresh ordinary test families, if suitable data are available. All must be disjoint from training, validation, development pilots, original test clips, and the five known stress videos. Reserve five new validation families (three ordinary and two occlusion-heavy) before collection; do not use the new heavy test cohort to tune the model. Record backbone-training exposure separately from scheduler split isolation.

Freeze ranking before any new tracking scores: descending median valid-but-hidden fraction, then median longest valid occlusion run, then canonical video ID. `scripts/score_occlusion.py` on the pinned scheduler branch already supplies the first two quantities. Compute these on the same deterministically selected 32 query identities that will be evaluated, initially valid and visible under the declared initialization protocol. Freeze the candidate pool, temporal extent, query sampling, family exclusions, and rejected-input replacement order. Visibility is allowed for offline selection/scoring only. It must not become an inference input.

Ordinary test: first 1,000 frames. Heavy test and the known stress cohort: full videos, with duration recorded; optionally provide a first-1,000-frame secondary view. Keep cohort means separate instead of pooling clips of different lengths into one headline number. If five eligible independent heavy families are unavailable, report the smaller declared cohort rather than weakening exclusions after seeing results.

For each frozen policy and fixed baseline, report full-video EPE, visible/occluded EPE, post-reappearance EPE over the first eight valid frames after a uniquely counted hidden-to-visible transition, threshold accuracy/survival, and costs. Freeze event-edge and missing-annotation handling first. Suggested descriptive duration bins: 0, 1–32, 33–64, 65–128, and >128 frames. Also inspect boundary phase and whether the longer candidate actually includes visible evidence; duration alone does not establish that it does.

## Final evaluation and paper deliverables

On the fresh ordinary and heavy cohorts, compare the frozen chosen policies with fixed 32/48/64/80/96/128 and a seeded random-length control; its distribution must be fixed on training/validation, not matched after opening test schedules. Run all comparators through the same implementation and document any infeasible length. Archive the original two test clips and five stress clips as historical/regression results; do not use them to choose the redesigned winner.

Required outputs: per-video error/runtime/memory table; accuracy-versus-runtime plot; candidate-length distributions and actual choice timelines; occlusion/reappearance breakdown; at least one improvement and one failure example without cherry-picking; complete source/model/input/score hashes and failed attempts. Use video/family-level uncertainty where possible, not independent-point error bars.

Gardenia and Vivian jointly choose the new headline only after the fresh freeze/test sequence. Keep original and redesigned results clearly versioned. Do not claim that a 1 cm hindsight pilot difference is an observed gain from retraining, or that measured runtime implies equal FLOPs. In Overleaf, preserve every `TODO Vivian` for Vivian and mark Gardenia's new prose in red for review.

## Thunder execution handoff

Use [Gardenia's Thunder execution guide](THUNDER_REDESIGN_EXECUTION.md) for the next agent. It records current access/storage constraints, exact source branches, remaining mixed-history implementation, cohort preparation, and the backup/deletion and spending gates. The guide is an execution specification; it does not mark GPU collection or redesigned-policy evaluation complete.

## Concrete first handoff

1. Gardenia: G1 saved-data index and handoff are committed. Continue with G2's new cohort inventory; verify restored GPU/data access without launching a paid job.
2. Vivian: pin the six-feature extractor and scorer; reproduce one original row, then generate both label sets and matched CPU fits.
3. Together: inspect the pushed model/scorer/feature receipts and freeze the full-policy validation configurations and paid-run plan. Mixed-history collection is deferred.
4. Gardenia: execute a real full-policy validation gate, then the declared validation batch. Gardenia/Vivian freeze policy choices before fresh testing.

The next GPU phase depends on those specific artifacts. The plan, prior scoring-window pilot, and G1 data handoff are available now; mixed-history collection is deferred; redesigned-policy rollout evaluation remains to be done.
