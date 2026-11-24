# Six-length collection update — November 23, 2026

This update supersedes the three-length/200-frame proposal below. The authorized
cohort is 10 official training videos, 2 official validation videos, and 3 held-out
test videos. Collect only train/validation labels. Use the first 1000 contiguous
frames, 32 registered queries, 294x518 input, overlap 8, seed 0. Ten boundaries
start at model frames 80,160,...,800 (prefix_chunks 2,4,...,20). Each saved predicted
fixed48 prefix forks independently into **32/48/64/80/96/128**, and each branch
then follows fixed48 to frame 999. Score source frames boundary+128 through999,
with exactly the same query identities for all six branches.

Version0.3 explicitly declares all six actions. Legacy0.1/0.2 artifacts keep their
original menus. Existing collector and exporter names retain `triple` for backward
compatibility;0.3 records require all six branch objects. Rows include explicit
`candidate_lengths`, six error fields, measured candidate memory and all pass costs.
The same four CPU model implementations now accept six target columns; the MLP
output width follows the declared target width. Mixed/undeclared action menus are
rejected. Historical presence masks and chosen_length/64 scaling are unchanged.
Synthetic fits are diagnostics only; no real scientific training has been run.

Source cohort selection is frozen by archive order, score-blind first eligible
canonical family, with test families reserved first, then val, then train.
Aliases characterN/rN and animalN/aniN map to one family. Exclude robot4 and scene_d78
(pilots), plus animal14/robot1/egobody/cnb_dlab_0215/animal10 already used by the
other development sweep. Keep retrieval hashes and rejection reasons. Canonical
name separation is enforceable; it is not proof that backgrounds/assets are unrelated.
Inspect scene metadata before asserting semantic independence.

The importer uses initially visible/valid in-bounds queries and offline motion
ranking. This is an annotation-based point-sampling protocol, not an inference
feature or a verified single-object segmentation. No future confidence or GT
visibility enters the scheduler feature vector. All candidates share those points.

Expected collection:120 boundaries,720 branch rollouts,240 rows divided into two
separate timing groups. There are100 training and20 validation boundaries, not240
independent examples. Replayed prefixes plus continuations total920 Point4D calls
per video,11040 calls for12 videos. GPU correctness checks and model loading are
additional. Four separate worker processes use CUDA_VISIBLE_DEVICES0/1/2/3.

After preparation and the six-action real-GPU gate, execute a frozen plan:

```sh
python scripts/run_scheduler_collection.py --plan /remote/plan.json --gpus 0 1 2 3 \
  --receipts /remote/receipts --upstream-root /remote/Point4D \
  --checkpoint /remote/point4d_final.pt
```

The executor validates frozen hashes before launching, records commands/logs,
audits each completed boundary, retains failed passes, and stops scheduling new
jobs after a failure. Already-running jobs finish; there are no automatic retries. `--resume-verified`
re-audits complete existing boundaries before skipping them, and refuses partial
or failed directories. Incremental batches retain earlier frozen input hashes.
Export the combined plan with export_scheduler_labels.py after collection.

The dedicated four-A10080GB instance is separate from every other agent's instance.
Current quoted four-GPU rate is $5.96/hour plus200GB disk ($0.06/hour); data staging
is separate. The earlier2–4hour estimate excludes download/setup and is extrapolated
from fixed48 timing, not a measured six-way throughput claim. Preserve200GB on the
worker and monitor free space; datasets/weights remain remote. No new spend cap was
requested after the user explicitly removed it. Do not select lambda to manufacture
mixed labels: collect raw outcomes now; resolve the scientific objective before
training or model selection. Test predictions/scores remain unused.

---

# Same-state scheduler collection

This pipeline extends the existing triple runner; it does not rebuild Vivian's
four CPU models. CPU verification uses constructed fixtures, never Point4D
measurements. No learned-policy improvement is established.

## Source and objective reconciliation

Remote inspection on 2026-11-23 found only `main` advertised. The former
`part-b/scheduler-models` history is preserved through merge `7ec8bb1`, with
model implementation `193a2df` and schema documentation `17dbcce`. This branch
starts from merged main `26ab3b9`, preserving integration `fd11047` and the
unrelated longer-context sweep. `sources/` is untouched.

Vivian's trainer predicts three errors and chooses predicted error + lambda *
peak GiB; its automatic lambda search explicitly seeks varied validation labels.
`COST_OBJECTIVE.md` instead declares full-policy EPE selection at runtime budgets
1.0/1.25/1.5 times fixed48, with peak memory reported separately. These are different
objectives. Seeking mixed labels is not scientific objective selection.

**Proposed resolution, pending user choice:** retain error regressors and collect
unpenalized errors, runtime and memory; use explicit lambda zero for surrogate
fits and select complete policies using full-rollout runtime-budget validation.
An accuracy-only predictor may continue choosing 64; that is a legitimate result.
Runtime-aware action selection still needs a declared runnable policy/configuration,
not a renamed memory penalty. Regression validation MSE is a diagnostic, not the
runtime-budget operating-point selector. No scientific fit or lambda choice was
made in this task. Exported tables disable automatic lambda selection; the trainer
rejects that path and any table containing failed boundaries.

A separate memory-penalty experiment would require an explicit prior penalty and
its own declared objective. A local peak penalty cannot establish lower whole-video
peak memory: one long pass can set the entire rollout maximum.

## Collection contract and feature timing

Use 200 contiguous frames, 32 frozen initial queries, resolution 294x518, overlap
8, seed 0, fixed48 predicted prefixes and fixed48 continuation. At prefix counts
1/2/3 the candidate starts are model frames 40/80/120. Score common later frames
104–199 / 144–199 / 184–199 respectively, after **all** candidates finish. Source
frame IDs may have a nonzero offset. The planner converts these exactly.

Each boundary independently replays its fixed48 prefix. It saves all completed
raw passes and `incoming_state.npz/json` **before** any candidate starts. The saved
state includes trajectories, confidence, original appearance descriptor and dtype,
overlap geometry, alignment transform, session/state IDs and window metadata.
The in-memory immutable snapshot is shared by all three branches, never replaced
with GT. Isolation fingerprints include appearance/geometry/transform as well as
tracks and confidence. Prefix history and every candidate/continuation pass remain
in the event journal and cost ledger. A failed attempt retains elapsed time and
available memory telemetry; no automatic retry or fabricated error label occurs.
Costs unavailable after hard termination remain unknown, never zero.

For prefix count k:

- `previous_accepted`: current summaries are raw prefix pass k-1; history is up to
  two passes immediately before it, indices max(0,k-3)..k-2, oldest first.
- `standard_pass`: current summaries are branch48 pass 0; history is the last two
  accepted prefix passes, indices max(0,k-2)..k-1, oldest first. The candidate is
  observed but has not been accepted as history.

All prefix `chosen_length` values are 48 because those are the actual executed
lengths. No history comes from hindsight winners. This version intentionally
supports fixed48-prefix data, not arbitrary behavior-policy trajectories.
For k=1 direct history is empty; standard-pass history contains the first prefix.
The unchanged trainer left-pads absent history with five zeros per slot and uses
`[median, q25, fraction_below_0.5, chosen_length/64, presence=1]` for a present slot.
Current features are the three documented confidence summaries, with finite-score
filtering inherited from `features.py`. No visibility, GT, future/alternative
confidence or occlusion durations enter feature extraction. Feature provenance is
retained as metadata; the trainer reads only its explicit feature whitelist.

Rows contain exact frame/query IDs, family, boundary, state, scoring interval,
continuation, GT hash, source/artifact hashes, hardware and all pass costs. Errors
are recomputed from branch contracts and GT using the existing scorer, with one
scale fit per branch on identical frame/query sets and complete coverage required.
`memory_gib` is **candidate-only allocated peak**, measured bytes / 2^30; it is
never substituted from the pilot defaults. `branch_costs` separately includes all
continuation costs and its peak. Prefix and standard-pass overhead are retained;
a deployed inspect/retry policy must charge the rejected 48 pass. Collection costs
are not whole-video adaptive-policy runtime measurements.

## Independent data declaration

Running frozen Point4D on all videos is possible, but fitting/choosing a scheduler
requires scene-family separation. The two pilot families are excluded by code.
This collector/exporter accepts train and val only and rejects test declarations
before opening annotations. Test score files are never needed here. Reserve
independent test families for later frozen-policy evaluation.

**Real scene identities remain unassigned.** The repository's available preparation
only identifies the excluded pilots. Do not rename them or invent independence.
Proposed bounded initial batch: four verified independent scene families, one
200-frame clip each; two train, two validation. Select/query them before looking
at prediction errors. This small batch checks collection viability; it cannot
establish broad generalization. Semantic family independence requires dataset
metadata review, beyond string-equality checks.

After verifying real scene names, use the existing importer/bridge runbook in
`PART_A_READY_TO_RUN.md`. Create a declaration JSON with this shape (paths below
are placeholders, **not** a runnable real-data fixture):

```json
{
  "families": {"train": ["VERIFIED_TRAIN_A", "VERIFIED_TRAIN_B"],
               "val": ["VERIFIED_VAL_A", "VERIFIED_VAL_B"]},
  "jobs": [
    {"input_manifest": "/remote/prepared/TRAIN_A/inputs/input_manifest.json",
     "sequence_manifest": "/remote/prepared/TRAIN_A/imported/manifest.json",
     "ground_truth": "/remote/prepared/TRAIN_A/imported/ground_truth.json",
     "prefix_chunks": 1, "output": "/remote/labels/TRAIN_A/b1"}
  ]
}
```

Add all 12 jobs: prefix_chunks 1,2,3 for each of the four actual scenes, with
unique output paths. Paths must name the actual importer/bridge outputs. The
planner refuses missing files, duplicate boundaries, missing split coverage,
family overlap, pilot families and insufficient clip length. Freeze once:

```sh
python3 scripts/plan_scheduler_collection.py --declaration /remote/labels/declaration.json --out /remote/labels/plan.json
```

`plan.json` includes exact argv commands, frozen manifest/annotation hashes and
call counts. Execute its commands serially only after the data/objective and
compute cap are agreed; existing outputs are refused. Preserve all logs and failed
folders. The underlying collector also supports `--dry-run`. Export afterward:

```sh
python3 scripts/export_scheduler_labels.py --declaration /remote/labels/plan.json --out /remote/labels/rows.json
```

Every attempted boundary is either two timing-group rows or an explicit failure.
Export returns 2 when any boundary fails; it never silently drops that boundary.
Real export requires clean-source Point4D CUDA/checkpoint provenance, measured
pass costs, frozen input hashes and the saved incoming state. `--synthetic` forces
`measured:false` and exists only for constructed CPU fixtures. Keep raw output
folders with the JSON; hashes alone do not preserve failed passes.

After objective/data approval, explicit-zero training under the proposed protocol:

```sh
python3 scripts/train_scheduler.py --rows /remote/labels/rows.json --out /remote/labels/models --lambda 0
```

Constant-label refusal is expected when data do not support the trainer's gate.
`--allow-constant-label` is diagnostic only and forces measured false. Model
fitting alone is not adaptive improvement. Actual model training and full-rollout
validation have **not** run. The existing validation runner/auditor/selector must
subsequently evaluate frozen executable policies at the runtime budgets.

## Bounded calls, storage and cost estimate

For 200-frame clips: each prefix-1 boundary costs 14 Point4D calls; prefix-2 costs
12; prefix-3 costs 10, including replayed prefixes and all terminal continuations.
Four scenes therefore require **144 calls**, no automatic retries, 12 boundaries,
24 rows split into two groups of 12. Rows from the same clip overlap and are not
independent samples. This count excludes setup and the pre-existing real-GPU
correctness gates, whose exact calls must be included in a final approved plan.

Reserve 100 GB disk, provisionally at most 10 GB for raw/state/audit outputs plus
source RGB/annotations, environment and weights. Check actual dataset/checkpoint
sizes before rental; large full-dataset archives do not fit this estimate. Save
only selected clips remotely. Raw overlap geometry can dominate snapshot storage;
measure the first boundary, and stop before using the reserved backup capacity.
No datasets, credentials or weights go to GitHub.

Thunder read-only pricing on 2026-11-23: A100XL 80GB $1.09/hour, disk $0.0003/GB/hour.
Using 100GB gives a conservative $1.12/hour allowance. At an **assumed, unmeasured**
10–30 seconds/call, 144 calls take 24–72 minutes, costing $0.45–$1.34. Adding 30
minutes for preparation/gates/backup gives 54–102 minutes, approximately
$1.01–$1.91. Proposed task-specific cap: two hours / $2.24, with no extra attempts
if setup/gates consume the reserve. Actual timing and gate count must be measured
before finalizing this cap; no speed guarantee is implied. This budget is separate
from the 80/96/128 sweep. Existing instances 0 and 1 were listed read-only and left
untouched. No new paid instance has been created.

Before paid execution: verify four real family assignments and retrieval paths,
resolve objective, complete representative importer/correctness checks, and obtain
an explicit task-specific cap plus backup/shutdown plan. CPU preparation does not
require a rental. A failed real gate stops collection; all costs still count.

## Initial annotation eligibility failures

Real preparation found initial-query reprojection outliers in ani6_new_ and
ani15_new_: respectively5563/5633 and7424/7462 initially visible valid front-facing
points were within2px. No Point4D scores informed this diagnosis. The explicit
`--initial-registration-filter` option excludes initially misregistered points
before the existing motion ranking, preserves original annotation IDs/pixels,
requires the declared point count, and retains the unchanged per-query2px and
all-frame p95 checks. The bridge recomputes the same eligibility rule. All earlier
failed preparation logs remain. Passing legacy selections are unchanged by this
filter because their highest-ranked selected points already satisfy it.

The scene_recording_20210910_S05_S06_0_ego1 matrices instead have orthogonality
error up to0.276; these are rejected by the existing rigid-camera guard. Do not
normalize these matrices, loosen tolerance or call that clip successfully prepared.
A second independently declared usable validation family is still required.

## Restart protocol (2026-11-24; supersedes the earlier pilot budget)

Current requested collection is six lengths (32/48/64/80/96/128), ten training
and two validation families, with three test families reserved without scoring.
Use the first 1000 frames, 32 queries, fixed48 overlap8 prefixes, and prefix counts
2,4,...20. Every alternative continues with fixed48 to frame999 and is scored on
candidate_start+128 through999. This totals120 boundaries /720 alternatives /
11040 model calls, excluding correctness gates. It produces two separate timing
groups, each containing120 rows, not240 independent decisions.

The previous GPU disk disappeared after account credit ran out. Its reported
24 completed boundaries were not backed up and are not recoverable labels.
Do not count them as available training data. The replacement two-GPU instance
rpm4e3pg was deleted at the user's request before new inference. Small preparation
logs were saved locally; selected video data must be prepared again.

The user authorized up to eight GPUs and no spending cap, with an alert above
$50 of restart spending. **Finish CPU/data preparation before renting GPUs.**
Only manipulate instances whose UUID is recorded for this task. CPU sandbox
access is unavailable on this account; local preparation must preserve a disk
reserve and may require additional storage before the entire cohort fits.

Every finished boundary now needs a checksummed off-host backup acknowledgement
before its worker advances. Start `scripts/receive_collection_backups.py` on the
local computer with `--host`, `--port`, `--identity`, `--known-hosts`,
`--remote-spool`, and `--destination`; keep `--reserve-gib 3` or higher.
The GPU executor requires `--backup-spool` and accepts `--sequence-ids` for
nonoverlapping machine shards. Bundles retain states, branch predictions, all
attempt ledgers, frozen contracts, exported rows, and execution logs. They exclude
RGB data, full source annotations, model weights and credentials. Missing or
invalid acknowledgement stops that worker; failed attempts are also bundled.
Resuming completed output requires both a fresh scientific audit and its verified
bundle plus off-host acknowledgement. The receiver rechecks the local archive
before acknowledging after a restart.

`collection_backup.restore_bundle(archive, sha256, new_directory)` verifies all
file checksums and restores to a new directory, never to stored absolute paths.
Original paths remain provenance only: remap contracts explicitly and re-prepare
pixels/weights before executing more boundaries. Synthetic recovery tests delete
the original boundary before restoration. They establish storage behavior only,
not real Point4D measurements or learned-policy improvement.

The runtime-budget versus memory-penalty objective remains unresolved. Collect
raw error, memory and runtime measurements now; defer scientific fitting and
lambda/model selection until the objective is settled. Never select lambda to
manufacture varied labels, or interpret local memory penalties as reduced
whole-video peak memory.

CPU-only dataset preparation (requires NumPy, OpenCV, Pillow, Requests):

```sh
python scripts/prepare_scheduler_cohort.py train --data-root /data/cohort --prepared-root /data/prepared
python scripts/prepare_scheduler_cohort.py val --data-root /data/cohort --prepared-root /data/prepared
```

These commands stream the pinned official archives and retain only selected
frames/annotations, with at least a4GiB free-space reserve by default. They never
read test scores or run Point4D. Existing progress receipts are not overwritten;
inspect an interrupted preparation before choosing a new destination. A status
of `downloaded_pending_family_review` is not permission to bypass split checks.
`--prefix-chunks 20 --sequence-ids SEQUENCE` on the executor restricts a first
real backup gate to one already-declared late boundary; normal collection then
resumes with its verified backup and all declared prefix counts.

### Local restart storage and resume

The laptop has limited free space. A source download stopped at the4GiB reserve
with five training and two validation clips prepared. These are input contracts,
not measured labels. `prepare_scheduler_cohort.py --resume` verifies retained
contract hashes, preserves accepted selections, skips known malformed scenes and
replays the compressed archive to reach remaining scenes. It cannot seek directly
to a gzip decision point; no inference results are invented or reused.

The external backup destination is a private Google Drive folder. Its connector
limits each upload to100MiB, so larger source archives use90MiB parts with a JSON
manifest of SHA256 checksums, sizes, order and Drive IDs. Before releasing a local
annotation cache, every uploaded part is streamed back and its hash/size checked.
Keep selected RGBs and prepared contracts locally; source annotation hashes and
the external recovery manifest remain available. This input-cache mechanism is
separate from the per-boundary off-host acknowledgement required during inference.

For tight local storage, `release_scheduler_annotation_cache.py --data-root DIR
--watch` releases only complete raw source annotations from scenes already listed
as prepared. It verifies their SHA256 and retained sequence/ground-truth contract
hashes first, records a recovery ledger, and never removes RGB inputs or model
outputs. The full raw annotations are reproducible from the pinned official
archive; selected ground truth and calibration receipts remain local. This is
cache eviction, not a claim that every full source annotation has an off-site copy.

`cache_scheduler_pixels.py --manifest MANIFEST --out CACHE` optionally writes
lossless PNGs of the exact prepared resized pixels. It checks a complete roundtrip
through the inference loader against the frozen pixel/query hashes. The returned
candidate manifest records original file hashes, source frame IDs and the original
manifest hash. `activate_cache(..., release_source=True)` preserves the original
manifest/bridge receipts and verifies original source hashes before releasing
re-downloadable originals. Use this only when beneficial for storage; resized PNGs
can be larger than compressed source JPEGs. Never alter the frozen pixel hash to
make a different preprocessing result pass. Future inference rejects changed
prepared pixels/query identities before loading the GPU model.

The second local preparation restart retained seven training/two validation clips.
The next raw annotation (scene_j716_3rd) is1511299914bytes. Resume now uses
`--reserve-gib 3`; the minimum remains3GiB. The preparer waits up to1800seconds
for required file space before abandoning its stream (`--wait-for-storage-seconds`).
GPU rental remains disabled until the complete cohort and backup checks pass.

Before rental, freeze and verify the full cohort with:

```sh
python scripts/freeze_scheduler_cohort.py --data-root /data/cohort --output-root /home/ubuntu/label-task/labels --out collection-plan-local.json
```

It requires10 native-training scenes and2 native-validation scenes,12 distinct
canonical families, no pilot/reserved-test family,1000 frames and32 queries each,
and the six-length menu. It decodes and hashes actual inputs before creating the
120-job/11040-call plan. Test scene names are reserved without opening test scores.
For transfer, remap only the job filesystem paths to the GPU data root; preserve
manifest bytes/hashes. Remote execution independently checks frozen hashes again.

The user subsequently authorized staged execution: start the eight prepared
training clips plus two validation clips while the final two training clips keep
downloading. `freeze_scheduler_cohort.py --allow-prepared-subset` explicitly
permits this; default behavior still requires the complete cohort. The subset
must retain split isolation, real-input checks, ten boundaries per included clip,
and920 calls per clip. `cohort_complete:false` distinguishes it from the full plan.
Append future verified clips without changing existing frozen jobs or repeating
completed boundaries. Downloads now reconnect at verified HTTP byte offsets while
preserving the live gzip decoder, rejecting ignored ranges or changed identities.

### 2026-11-24 annotation-coverage correction

All 120 original boundaries finished inference. Two `ani18_new_f` exports,
accepted-prefix counts 18 and 20, correctly failed because their shared scoring
intervals (848–999 and 928–999) contain zero valid annotations for the selected
queries. The last valid annotation is at frame 821. This is not a missing
prediction, CUDA failure, or visibility-based feature. Keep both attempted runs
and costs; never turn absent ground truth into zero error.

The planner and executor now reject zero-valid-annotation scoring intervals
before GPU execution. Visibility is not used by this check. Test annotations
remain forbidden. This annotation-availability criterion is a label-preparation
filter, never a scheduler inference feature.

Supplementary replacement boundaries use prefix counts 15 and 17 (candidate
starts 600 and 680; common scoring begins 728 and 808). These are the latest two
previously unused fixed-48 prefix boundaries whose declared later intervals
have valid annotations. They are selected by annotation availability and frame
order, not prediction errors, confidence, or winning lengths. Candidate lengths,
query identities, continuation, scoring endpoint, and split stay unchanged.
This is a documented post-collection amendment, not the original uniform grid;
retain original rejections in the cohort manifest and cost accounting. Results
must identify replacement boundaries explicitly. GPU reruns of the original
unscorable intervals would not recover missing annotations.

### Prepare reserved test inputs, without evaluation

Use a separate root and the frozen train/validation family declaration. This
prepares the first 1,000 RGB frames, 32 initially registered queries, source
hashes and isolated scoring contracts. It does not run Point4D, compute test
scores, fit a model, or select an objective/lambda. Only the exact pre-reserved
sequences `dancingroom1_3rd2`, `seminar_g110_0315_ego1`, `ani12_new_f` are eligible.
No replacement sequence is selected silently. Test annotations must remain in
this separate root and must never be passed to the training collector.

```
python3 scripts/prepare_scheduler_cohort.py test \
  --data-root /PATH/WITH/SPACE/point4d-test-inputs \
  --prepared-root /PATH/WITH/SPACE/point4d-test-inputs/prepared \
  --isolation-plan /PATH/TO/collection-plan-local-full.json \
  --reserve-gib 3
```

Add `--resume` only for a prior preparation with the identical isolation plan.
The official compressed test archive is streamed once; three separate readers
would repeatedly download the same compressed prefix. No GPU rental is needed.
Allow at least 6 GiB free to start, including the 3 GiB reserve; actual annotation
sizes can require more. If space runs low, preparation pauses before writing the
next member instead of consuming the reserve. Registration checks may read
annotations but never produce model test scores. Keep prepared ground truth
separate from training/preprocessing/model-selection inputs.

For explicitly authorized low-storage test preparation, `--reserve-gib 0.5
--release-prepared-annotations` permits a 512 MiB reserve. Source annotation
caches are released one scene at a time only after registration and retained
contract/source checksums verify. The release ledger records recovery from the
pinned dataset; source annotations are reproducible caches, not offsite backups.
Prepared RGBs, selected GT, manifests and all measured results are retained.
Train/validation preparation still requires the 3 GiB minimum. Large individual
archive members can still pause preparation if available space is insufficient.

### Original third test clip retained as diagnostic input

The user elected to retain `ani12_new_f`, not replace it. Its original 32 queries
pass initial registration (maximum 1.852724px), but the full visible/valid
projection check has p95 2.207841px and maximum 2.838270px. There are 259/3056
observations above 2px across 72 frames. Numerical precision changes projection
by less than 0.0001px; inverting extrinsics is worse. This does not establish a
specific source-data root cause. No tracker scores were examined.

An explicit `diagnostic_projection=True` opt-in is available only for test
imports. It preserves a failed full-sequence projection status while still
requiring the original per-query initial check and valid camera matrices. The
input bridge additionally requires `diagnostic_only=True`, rechecks source and
contract identities, and emits `projection_status:unverified` and
`purpose:diagnostic_only`. These inputs cannot pass the final-study readiness
gate. Defaults and the 2px threshold are unchanged. They cannot be used to claim
three fully validated primary test scenes. The other two reserved test inputs
remain fully registered. No inference, scoring, objective selection or model
fitting is performed by this preparation path.
