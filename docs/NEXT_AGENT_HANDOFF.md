# Next agent: recover collection status, then train and validate

## Assignment

Continue Gardenia's CS2883 Point4D project from the completed integration work.
First establish whether the collected training artifacts are recoverable. Once
the required measured labels are complete and backed up, train the existing four
models, prepare the frozen validation sweep, and run/audit validation within the
user's established compute authorization. Produce the selection receipt and
deployment configurations. Do not choose settings using test results.

## Critical latest status — November 23, 2026

Latest downstream continuation check:

- Collector session `01a20a40-df63-7763-94be-3e9fdf1e68c1` reports a restart:
  **2 of 10 training videos prepared**, validation downloading, and actual label
  collection not started. It reports two provisioned GPUs idle during setup;
  this is the collector's update, not an independent hardware check.
- The collector still owns preparation, collection, and verified off-host backup.
  Do not treat its idle conversation status as abandonment of those jobs.
- No other inspected session owns downstream training/validation. This
  continuation session (`01a20b05-d248-73b0-a7bb-3435a428f24f`) handles that work
  once a complete audited, backed-up measured export is available. None was
  available at this check; no research training or validation was started.
- Committed collector fix `f963ab2` was integrated as `67555c0`: canonical pilot
  aliases are rejected. The 31 affected scheduler/export/integration/executor
  tests pass. Uncommitted collector backup/provenance changes were inspected
  read-only and remain owned by the collector; compare its final revision again
  before exporting or consuming labels.

Historical loss/recovery context, superseded for current running status by the
restart update above:

- Last verified progress: **24 of 120 audited boundaries**. This is historical,
  not a current count and not evidence that those files are recoverable.
- Thunder showed **no instances or snapshots**, and the collection host refused
  SSH. No final label export or external backup was found.
- Artifacts had been saved on the GPU instance's disk. The agent is investigating
  whether instance **`xdd0aoyb`** and **`/home/ubuntu/label-task`** can be restored.
- Running out of credit was discussed as a possible cause; the cause and disk
  recovery outcome are not established by this handoff.
- Collector code is reported pushed to GitHub. Code survival does not establish
  data survival. Do not say collection is finished or still running without a
  fresh check.

Read the latest recovery updates before doing anything dependent on these facts.
The existing collection/recovery agent owns that investigation; do not start a
duplicate collection or interfere with its work. No research GPU was created,
modified or deleted by the integration task.

## Where to work

- Repository: `gardenialiu2/point4d-adaptive-context`.
- Integration worktree:
  `/Users/gardenialiu/Documents/Codex/2026-10-24/new-chat/point4d-integration-tests`
- Branch: `integration/six-length-cpu`.
- Latest implementation commit: `67555c0` (pilot-family exclusion fix), following
  the main six-length implementation `d51ff3ac6366ea0e66fc214c60061a865a806272`.
- Earlier integration merge: `6f8ddb1`.
- The continuation published `integration/six-length-cpu` through the connected
  GitHub app after local Git network/authentication failed. Initial published
  snapshot: `ae5ef30fb13cbe425ce7b5db96958752460a2049`, with file tree
  `d1ec556a2cb4063d12ed6ff01eb0ed601d0e1cda`, exactly matching local source commit
  `689ca0acb92c79bb53573e9ee5b4c79d71248cc0`. Main, collector `f963ab2`, and scheduler
  `2c3ddf9` histories are retained as parents. Original local integration commit
  IDs remain in this worktree; the API-published commits have different IDs.
  Fetch/check the current remote branch and its file tree before transferring or
  continuing work; do not assume the local and remote commit IDs are identical.
  Preserve any newer user/agent changes before editing.
- Original project checkout:
  `/Users/gardenialiu/Documents/Codex/2026-10-24/new-chat/point4d-adaptive-context`.
  It contains unrelated untracked local work; leave it alone.
- Collector checkout observed in the other agent's tool output:
  `/tmp/point4d-scheduler-labels`.
  Session records were under `outputs/scheduler-data-preparation/`, including
  `active-session.json`. Inspect as data, do not expose credentials or alter that
  agent's checkout. Its branch may contain fixes newer than the integrated base.

## Agent sessions to inspect

Use `codex_tui.read_thread` for current messages/status; do not rely on titles or
old summaries. Read-only checks do not require sending the agent a new task.

- Collector/recovery: `01a20a40-df63-7763-94be-3e9fdf1e68c1`
  (“Implement scheduler label export”).
- Fixed baseline sweep: `01a20a2f-9ebe-7752-b610-fc4e6a8b4432`.
  Reported five scenes × six lengths × three repeats = 90 exploratory runs,
  backup verified and its instance deleted. These are development results,
  not the new untouched test set.
- Integration/handoff conversation: `01a20a53-21b8-7eb1-8fed-a7b5bca41d35`.
- “Run A/C pilots” is a different course project. Do not touch its GPUs or files.

## Implemented and verified

The integration branch combines collector base `d215cd7` and Vivian's six-length
scheduler `2c3ddf9`, then adds:

- Synthetic export → training → checkpoint loading → live policy integration.
- Six-length fixed/random/confidence/learned policies in the same runner.
  Every v0.3 policy starts at fixed48, then chooses from 32/48/64/80/96/128;
  overlap stays eight and Point4D stays frozen.
- Runtime objective: predicted error + lambda (m/s) × frozen per-length runtime
  estimate. Estimates are median candidate-pass seconds from training rows only.
  Memory is reporting/feasibility only. Final selection uses actual full-video
  validation wall time, not this estimate.
- Causal history fix: current confidence plus the two preceding accepted chunks;
  the current chunk is not duplicated in the history block.
- Training CLI filters `previous_accepted`, rejects test rows, requires lambda
  zero, and leaves `selected_model` null. Label-MSE rankings are diagnostic.
- Frozen candidate enumeration, checkpoint hashes, validation-only batch plans,
  raw-artifact auditing, budget-based selection, and deployment receipts.
- Test-time learned/confidence configs must retain the validated parameters and
  reference the unchanged selection receipt.

Verification: full suite **307 passed** with three dependency deprecation
warnings. After the final configuration-snapshot change, **37 affected tests
passed**. A mock-CUDA test ran all nine policies × three repetitions on an
analytic validation video through the real producer, scorer, auditor and
selector. These are software tests, not real model measurements.

Read `docs/SIX_LENGTH_VALIDATION.md` for the complete workflow. The original
gaps in `docs/SIX_LENGTH_INTEGRATION.md` are historical and now addressed.

## First actions

1. Read this file, `docs/SIX_LENGTH_VALIDATION.md`, the latest collector/recovery
   messages, and the current Git status. Explain to the user whether artifacts
   are recovered, still being investigated, or confirmed unavailable.
2. Locate the frozen collection declaration, raw pass artifacts, incoming-state
   files, receipts, and any completed `rows.json`. Do not manufacture a declaration
   from an assumed video count. The last discussed plan was 10 train + 2 validation
   + 3 test videos, with 10 boundaries per train/validation video, but the actual
   frozen files are authoritative; a validation replacement was being prepared.
3. If artifacts are recovered, preserve a verified external backup before
   resuming. Use the collector's existing audits/resume logic to identify complete
   versus interrupted boundaries. Do not rerun successful audited boundaries.
   If data are unavailable, establish recovery/recollection scope and the current
   compute authorization before provisioning anything. This handoff itself does
   not establish a new paid-compute budget or authorize deleting other jobs.
4. Compare any newer collector fixes with this branch before consuming its output.
   Preserve scientific identities and provenance. Do not switch code under an
   active run or silently change families, queries, boundaries, or endpoints.
5. Require a complete, audited, backed-up measured label export before research
   training. It must contain all six finite errors, causal features/history,
   declared train/validation splits, and pass runtime/memory ledgers. Resolve
   explicit failures rather than dropping them or setting measured=true by hand.

## Commands after the data gate passes

Run from the integration checkout, using the actual verified paths. The paths
below are conventions, **not a claim that these artifacts currently exist**.
Choose new output directories if any already exist; preserve earlier outputs.

```sh
python scripts/train_scheduler.py \
  --rows data/scheduler/rows.json \
  --out outputs/scheduler --lambda 0

python scripts/prepare_scheduler_validation.py \
  --rows data/scheduler/rows.json \
  --scheduler outputs/scheduler/previous_accepted/scheduler.json \
  --output outputs/validation-candidates

python scripts/prepare_policy_batch.py \
  --study data/scheduler/study.json \
  --protocol configs/policy_measurement_protocol.json \
  --candidates outputs/validation-candidates/candidates.json \
  --output outputs/validation-plan \
  --runs-root outputs/validation-runs
```

`study.json` is a frozen `point4d_study_split_manifest` with prepared RGB bridges
for all train/validation/test families. It is distinct from the collection jobs
declaration. Use the existing `scripts/freeze_study.py --prepared-inputs ...`
if needed; retain the same agreed splits and identities. The planner generates
commands for validation only and does not launch GPUs.

The default grid is **26 configurations**: 6 fixed, 1 random, 3 confidence, and
4 models × 4 runtime lambdas (0, 0.001, 0.01, 0.1 m/s). With two validation
videos, that is **156 measured rollouts plus 156 warmups**, plus smoke checks.
Estimate costs from the fixed128 smoke before starting the grid. A smaller grid
may be declared before scoring, not chosen retrospectively from results.
The auditor requires the same GPU/hardware identity across compared runs; do
not distribute this sweep across multiple GPU UUIDs without a separately reviewed
protocol change. Collector parallelism does not imply validation parallelism.

Generated commands use absolute paths. Prepare on the intended execution host
after transferring the clean integration commit and verified data/model files,
or regenerate into a new directory there. Run the listed smoke checks, then
`run_argv` and `score_argv` from `commands.json`, retaining failure artifacts and
all raw passes. Do not rerun failures solely to select favorable scores.

After every planned validation measurement and score is available:

```sh
python scripts/freeze_scheduler_validation.py \
  --plan outputs/validation-plan/validation-plan.json \
  --runs-index outputs/validation-plan/runs-index.json \
  --output outputs/validation-frozen
```

This recomputes/checks raw evidence before selecting lowest mean video EPE under
the 1.0x fixed48 runtime budget. It preserves 1.25x/1.5x secondary results and the
fixed48 fallback. It writes `validation-selection.json`, `audit.json`,
`deployment.json`, and qualified frozen policy configs. If the evidence gate
fails or no learned model qualifies, report that result; do not force a learned
winner or change lambda using test scores.

## Completion/handoff back to the user

Report recovered/completed boundary counts with their evidence, label/backup
paths and checksums, source revision, trained model paths, declared validation
grid and actual costs, the audited selection receipt, and the exact next step.
Distinguish implemented, CPU-tested, GPU-verified, and measured results.
Do not launch test evaluation until settings are frozen and the appropriate
execution scope is established. Do not write the students' report first draft.
Record actual assistance in `docs/AI_USAGE.md`.
