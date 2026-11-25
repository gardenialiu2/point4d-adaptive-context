# Single-pass validation and test amendment

Execution is complete: [results and artifacts](SCHEDULER_SINGLE_PASS_RESULTS.md).
No learned setting met 1.0x, so no primary test comparison was run. Both owned
GPU instances were backed up and deleted.

The user explicitly requested the bare minimum, without repeats, on 2026-11-25.
This supersedes the three-repeat and repeated full-video-warmup requirements in
SCHEDULER_VALIDATION_EXECUTION.md for the remaining experiment. The historical
protocol and all its raw attempts remain unchanged and recoverable.

## Remaining work

CPU auditing verified 66 historical completed validation attempts and retained
one failed attempt. This includes the 59 assigned-shard measurements previously
reported and seven earlier attempts that were excluded by the old partition.
Raw pass/state chains, causal learned actions, confidence, stitched predictions,
archived input contracts, model/config hashes, costs and scores were checked.
Scores were recomputed from the saved predictions. No new Point4D run was made
by this CPU audit, and no test score was opened.

The inventory supplies 31 of the 40 learned-setting/video pairs with a usable
fixed48 reference. Selection of saved attempts uses earliest start time among
eligible completed runs, never the best tracking error or fastest repeat.

Only nine learned-setting/video pairs remain. Run one new fixed48 reference
for each of the two validation videos, then share it among that video's new
candidates on the same physical GPU. This is **11 new validation rollouts**.
If a learned setting meets the primary validation budget, testing then needs
**six rollouts**: that setting and fixed48 once on each original test video.
The maximum planned work is **17 new full-video rollouts, zero automatic
repeats, and zero full-video warmups**. No training or new model fitting is needed.

The two validation workers contain six jobs for ani16_new_ and five for
ani1_new_f, including their references. They can run concurrently on two
A10080GB GPUs. Finish CPU preparation and establish independent backup and
shutdown supervision before renting them. Never use another agent's GPUs.

## Comparison and reuse rules

Each setting is scored on both full validation videos using the original frozen
frames, queries, input/GT identities, six-length action menu and model weights.
An individual setting/video row is paired with fixed48 on the **same physical
GPU**, software/checkpoint, inputs, scoring, core source and warmup regime.
Different videos/settings may use different physical GPUs of the same class.
This replaces the old requirement that a complete setting and all repeats
share one physical GPU; it does not pretend different GPUs have identical timing.

Historical measured runs had one separate warmup; their historical references
also had one. New measured runs have none; their new references also have none.
Never directly pair a warm historical candidate with a cold new reference.
Keep each regime/device visible in the table. The full measured execution
timer and inference/decision/state-copy/callback cost scope are unchanged.

For each setting, sum its two actual video runtimes and separately sum its two
matched fixed48 runtimes. Compare these totals for the 1.0x/1.25x/1.5x budgets.
Do not average per-video runtime ratios or silently substitute a different
reference. Choose the lowest equal-video mean 3D error under each budget.
Peak memory is reported separately and does not choose the setting. Single
observations do not support repeated-run timing precision or significance claims.

The actual model, runner, tracking handoff, confidence/history and scorer source
files must match across old/new runs. The v2 protocol loader and CLI bounds
handling are explicit administrative source differences, with both revisions
retained. The raw auditor checks recorded historical sources against Git and
checks execution/scoring sources against the audited checkout.

A failed candidate is retained and reported infeasible; it is not automatically
rerun. A failed reference, missing unattempted pair, changed input/cohort, or
unacknowledged backup cannot justify a selection. All three budgets are frozen
from validation before any test score is read. No eligible primary means no
test-policy selection is invented. Test overbudget results are reported without
changing lambda or the selected model.

The original test videos remain dancingroom1_3rd2, seminar_g110_0315_ego1 and
ani12_new_f. The last remains diagnostic-only and is reported separately from
the two validated test scenes. No replacement or projection-threshold change
is made. Training-label collection and previous_accepted training inputs remain
separate from this evaluation.

## Commands

Use a clean checkout of part-a/scheduler-validation-runtime. The original frozen
directory contains plan.json, jobs.json and study.json recovered from the saved
GPU metadata. SAVED_BACKUPS contains the per-node immutable archives and their
verified receipts. SINGLE_PASS is a new output directory outside the source tree.

```sh
python scripts/prepare_single_pass_resume.py prepare \
  --backups SAVED_BACKUPS --frozen ORIGINAL_FROZEN \
  --study ORIGINAL_FROZEN/study.json --out SINGLE_PASS
```

Restore the prepared execution snapshot and its frozen RGB/input/checkpoint
identities. The cloud supervisor must verify access to durable backup storage,
deliver a fresh off-host acknowledgement, and own instance deletion independently
of the Mac before CUDA begins. Cloud supervision is not established merely by
preparing these files. No GPU was rented by this amendment.

Copy new-validation-jobs.json to the workers. Each video's reference and
candidates must stay on its assigned device; use one GPU per worker instance.
Start the off-host receiver for a new spool/destination, then on each worker:

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python scripts/run_single_pass_jobs.py \
  --jobs NEW_VALIDATION_JOBS --scene ani16_new_ \
  --receipts SINGLE_PASS_RECEIPTS --backup-spool SINGLE_PASS_SPOOL \
  --upstream-root UPSTREAM --checkpoint CHECKPOINT --status WORKER_STATUS
```

Use ani1_new_f for the other worker. Source output paths and repeat IDs are
already frozen in the job declaration; do not reuse an old output directory.
Every actual attempt is bundled and acknowledged off-host before the next job.

Audit the newly received validation bundles, then freeze all budgets:

```sh
python scripts/prepare_single_pass_resume.py audit \
  --backups NEW_VAL_BACKUPS --frozen ORIGINAL_FROZEN --out NEW_VAL_INVENTORY
python scripts/prepare_single_pass_resume.py freeze \
  --resume SINGLE_PASS/resume-plan.json --new-inventory NEW_VAL_INVENTORY \
  --out SUMMARY/frozen-settings.json
python scripts/prepare_single_pass_resume.py test-jobs \
  --resume SINGLE_PASS/resume-plan.json --freeze SUMMARY/frozen-settings.json \
  --test-progress FULL_DATA/test-full-progress.json --frozen ORIGINAL_FROZEN \
  --out TEST_JOBS
```

Back up SUMMARY/frozen-settings.json as an immutable bundle with an off-host
acknowledgement before starting test workers. The same worker command then uses
TEST_JOBS, each original test scene, and the additional arguments:

```sh
--freeze SUMMARY/frozen-settings.json --freeze-backup FREEZE_READY_RECEIPT
```

The worker verifies the frozen file's SHA256 inside that acknowledged backup.
Audit test bundles only after the freeze, in a separate test backup directory:

```sh
python scripts/prepare_single_pass_resume.py audit --split test \
  --freeze SUMMARY/frozen-settings.json --backups NEW_TEST_BACKUPS \
  --frozen ORIGINAL_FROZEN --out TEST_INVENTORY
```

Retain all raw results, errors and costs; verify durable off-host copies before
deleting only the owned instances. Flag combined estimated spend above $50.
The earlier collection/evaluation estimate was $39.87, excluding snapshot storage.
Do not commit weights, credentials or datasets, and do not merge into main.

## CPU verification

```sh
python -m pytest tests/test_single_pass_evaluation.py \
  tests/test_policy_batch.py tests/test_cost_objective.py \
  tests/test_parallel_scheduler_grid.py tests/test_validation_artifacts.py -q
```

These tests use explicitly marked synthetic CPU fixtures, including a mocked
CUDA boundary to verify that the actual producer executes exactly one measured
session with no full-video warmup. They check quality-blind reuse, matched
references, unchanged scoring cohorts, split isolation, failed-attempt handling
and the validation freeze before tests. They are not evidence of adaptive
tracking improvement. Historical measured outcomes remain independently audited.
