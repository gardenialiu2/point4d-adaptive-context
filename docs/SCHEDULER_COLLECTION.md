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
