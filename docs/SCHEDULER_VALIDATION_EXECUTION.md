# Frozen scheduler validation and test execution

**Current remaining-run protocol:** the user's 2026-11-25 single-pass amendment
in [SCHEDULER_SINGLE_PASS.md](SCHEDULER_SINGLE_PASS.md) supersedes the repeated-run
and full-video-warmup requirements below. Historical results remain unchanged.

This branch runs Vivian's supplied20setting grid without refitting weights.
The user supplied runtime-budget selection instructions on2026-11-24. They
supersede the ZIP README's older instruction to stop before choosing a winner.

Input ZIP SHA256: e393a72362f258133d07a7f761bceb3f94b087be0dd715f2cf5dafbb0a9e67b5.
Vivian source branch: vivian/dynamic-point4d, ef32755. Unzip the archive at the
repository root, keeping scheduler-validation-grid next to src. Artifacts are
ignored by Git; do not commit model JSONs or image data.

The four model weights are identical across their five lambda values (0,.001,
.01,.05,.1). Lambda changes the action rule using the original memory vector;
the external validation objective uses measured full-rollout runtime and 3D
error. Peak memory is reported separately, not added to the selection score.
No automatic varied-label lambda selection or new fitting is performed.

## CPU preparation

Full source videos replace the earlier1000frame preparation prefixes, which
remain unmodified. Exact validation IDs: ani1_new_f(1439frames),
ani16_new_(1515frames). Exact test IDs: dancingroom1_3rd2(3200),
seminar_g110_0315_ego1(2540), ani12_new_f(1321). Queries are registered once by
the corrected importer and held fixed across every policy/repeat for that video.
All input pixels/query identities and source contracts are hashed before CUDA.
Test annotation registration is input preparation, never tracking-score selection.

```
python scripts/prepare_full_evaluation_inputs.py val --root FULL_DATA \
  --isolation-plan COLLECTION_PLAN
python scripts/prepare_full_evaluation_inputs.py test --root FULL_DATA \
  --isolation-plan COLLECTION_PLAN
python scripts/prepare_scheduler_validation_grid.py \
  --full-progress FULL_DATA/val-full-progress.json \
  --cohort-root ORIGINAL_COHORT_ROOT --out FROZEN --runs-root RUNS/validation
```

The preparer streams pinned aharley/pointodyssey revision
4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb, saves only exact declared scenes, stops
once all are attempted, and releases source NPZ caches only after retained GT,
RGBs and source identities verify. Full sources remain re-downloadable. No test
tracking scores are computed during preparation.

ani12_new_f remains diagnostic-only per user instruction: its original1000frame
projection p95 was2.207841px against the unchanged2px gate. Full-video preparation
records its own projection result without claiming validated primary status.
It is evaluated/reported separately from the two validated primary test scenes.
No replacement is introduced and no threshold is loosened.

## Causal history correction

The supplied runner's accepted history included the chunk already providing
current confidence. Its history slice was [-2:], duplicating that chunk.
It now uses [-3:-1]: current confidence comes from the most recently accepted
chunk; history contains up to two strictly earlier accepted chunks, oldest first.
Executed chunk lengths are retained. This matches the collection/trainer schema.
The auditor independently recomputes each learned action from raw completed-pass
confidence and those earlier chunks. Defaults(.5low confidence,.25quantile),
bootstrap48, padding/presence convention and supplied model weights are unchanged.

The measurement provenance helper now supports explicit v0.3 six-length manifests
and fingerprints the scheduler JSON in each effective configuration. Pixel/hash
checks and corrected registration logic are carried from the collection branch.

## Execution and selection

Use one physical80GB GPU for the whole comparison: the existing audited
selector requires identical GPU UUID across all videos/settings/repeats. Another
agent's instances are never reused or modified. A10080GB costs approximately
$1.12/hour including100GBdisk at the inspected rate. No GPU is rented while
CPU input preparation is pending.

There are21configurations(20learned plus fixed48), two validation videos,
three measured repeats per config/video, and one separate same-policy full
warmup per measured rollout:126measurements+126warmups. Seeds are0for all repeats.
Order is shuffled with2883. All inference, feature/decision computation, state
copies and callback journaling are charged to full_policy_execution_wall;
input preparation, model loading, warmups and final export are separate.
Warmups and model-loading costs remain retained even though excluded from the
runtime ratio. Worst-case validation pass calls are15084(before correctness
checks), based on32frame candidates; all128afterbootstrap gives3684calls.
Actual costs, not these bounds, determine selection.

```
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python scripts/run_scheduler_validation_grid.py --frozen FROZEN \
  --test-progress FULL_DATA/test-full-progress.json --receipts RECEIPTS \
  --backup-spool SPOOL --upstream-root UPSTREAM --checkpoint CHECKPOINT \
  --summary SUMMARY
```

Start the checksum-verifying receive_collection_backups.py on the Mac before
execution. Each measured rollout plus its warmup/raw passes is archived and
acknowledged off-host before another starts. Failure preserves partial artifacts
and stops new work; incomplete attempts are never silently retried or selected.
The receiver can restore bundles without the original GPU. Input pixels and
weights are prepared independently. Keep sufficient local reserve for backups.

The adapter audits raw arrays, state chains, accepted/rejected passes, frozen
weights, causal actions, source revision, hardware, full frame/query identities,
warmups, costs and recomputed validation scores. Tables aggregate median runtime
per video then sum videos; EPE is averaged across repeats per video then equally
across videos. Memory is maximum allocated/reserved peak, never summed.

For each1.0x/1.25x/1.5x budget, select the learned setting with lowest mean EPE
whose total runtime is <= the matching fixed48 budget. Tie-break by lower runtime,
then configuration ID. Fixed48 is the reference, not one of the20trained settings.
If no learned setting meets a budget, report none without relaxing it. No primary
test policy is invented if the1.0x selection is empty.

All three budget settings are frozen in a validation-only receipt. That receipt
must be backed up and acknowledged before any test score is opened. Only the
primary frozen setting plus fixed48 is then run on the three original test
videos, again with three measured repeats and separate warmups. The diagnostic
third video's numbers are separate from the primary two-video aggregate. An
observed test runtime above1.0x is reported without replacing the setting or lambda.

The outputs include canonical-validation.json, its audit receipt,
validation-table.json, frozen-settings.json, test-results.json and all per-run
raw artifacts and off-host backups. GPU deletion happens only after preserving
all results; do not leave completed task instances idle. Never delete another
agent's instance. Flag total restart spend above$50; there is no spending cap.

## Parallel execution amendment

The user requested parallelization on2026-11-24 before any test tracking scores.
Four A10080GB devices now divide the20settings. Each complete setting (both
validation videos and all repeats) shares its physical GPU with a complete
fixed48 reference on that GPU. Existing same-device measurements are reused
when assigned to that shard; all other attempts stay archived but are excluded
from the matched comparison. Partitioning balances saved completion counts
only, never error scores. No repeats or warmups are dropped.

Every shard is audited by the original strict single-GPU adapter. The aggregate
requires identical GPU class/software/checkpoint/source/input/scorer identities,
exactly one shard per setting, and all20settings. Eligibility uses candidate
total median runtime divided by its same-GPU fixed48 total median runtime.
Mean validation EPE selects among settings satisfying that matched ratio.
The table retains raw runtimes, each reference runtime, ratio and GPU UUID.
This explicit matched-device extension supersedes the earlier single-physical-
GPU execution constraint for the combined table; it does not assert identical
raw timing across devices. Freeze all budgets before any test result.

The parallel controller is deployed outside the measured source checkout. All
measured runner instances remain at afbd567, preserving hashes for reusable
sequential measurements. The controller's own source SHA256 is retained in
each shard summary. The final test videos may run concurrently, each frozen
policy and fixed48 pair on the same GPU. Test ratios are reported without
changing the setting. Preserve the third scene's diagnostic-only designation.

### Backup transport recovery

During the first parallel attempt, local storage pressure and SSH acknowledgement
timeouts stopped queues after completed inference. All pending run/score files
were preserved; four archives were then verified locally and their acknowledgements
repaired. No completed Point4D inference was repeated for this recovery.

The policy backup receiver now batches remote receipt listings, reuses a persistent
SSH connection, retries transport failures, and avoids rewriting matching remote
acknowledgements. It retains a512MiB local reserve. The external controller can
wait for delayed acknowledgements and resume from an already completed, scored,
verified archive without rerunning inference. Incomplete runs remain ineligible.

Reproducible full-video RGB caches were released from the Mac only after checking
all10015GPU-side copies and local frozen source hashes. Source revision, per-file
hashes, retained prepared GT/contracts, recovery ledger and measured outputs remain
local. Original frames remain downloadable from the pinned official dataset. An
additional full-test Drive archive attempt was incomplete and is marked unusable;
it is independent of the verified measured-result backups.
