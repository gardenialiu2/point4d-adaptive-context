# Point4D validation: cloud supervision handoff

**Final 2026-11-25 status:** the single-pass validation grid is complete.
No learned setting met the 1.0x runtime budget; the test stage was skipped.
Both active task instances were deleted after verified backups. See
[the result report](SCHEDULER_SINGLE_PASS_RESULTS.md) and
[shared download index](https://drive.google.com/file/d/1el6szVI2jr2BWxT3kpHT1yy_N68nIy_G/view).
Execution used local Mac supervision with idle-sleep prevention. A cloud agent
or GitHub Actions supervisor was not deployed. No GPU remains rented for this task.

**2026-11-25 amendment:** follow [SCHEDULER_SINGLE_PASS.md](SCHEDULER_SINGLE_PASS.md)
for the remaining work. Reuse the audited saved pairs; do not restart the old
144-measurement schedule. The new plan needs 11 validation runs and, if a primary
setting qualifies, six test runs. No automatic repeats or full-video warmups.

The audited single-pass inventory, selected saved pairs, original frozen inputs,
and the 11-job declaration are in:
https://drive.google.com/file/d/1pcIvbRusTgMTMmj7HPnxbKSEy3hxQpQO/view
Size: 34961 bytes. SHA256:
da9e77471a4e57ca9412029246a77cad0852f50ce5cb94f2150f40a4c141103d.
This is CPU preparation; no GPU jobs or cloud supervisor were launched by it.

This is a handoff record, not evidence that a cloud supervisor has started.
Before shutdown, the Mac owned backup acknowledgements and GPU deletion.
All GPU instances have now been deleted; the user may power off without leaving
GPU hourly charges running. Future cloud supervision is not configured yet.

## Current status: stopped for flight

At 2026-11-24 18:15 UTC all four owned GPU instances had been deleted; a
subsequent Thunder inventory confirmed no instances running. No cloud supervisor
was launched. Do not treat the historical node IDs below as live resources.

Saved: 59 completed assigned-shard comparison measurements and one failed
attempt, plus retained earlier attempts. Validation is incomplete, no policy
has been frozen, and no test tracking scores have been computed. Every current
run was allowed to finish and receive an off-host backup acknowledgement before
its controller was stopped and GPU deleted.

All measured raw backups and final device metadata are also in seven parts at:
https://drive.google.com/drive/folders/16qJe77mBkwgO1VvN_sYu9PNdU6rmy5o_
Use the folder's manifest and README; verify archive and member SHA256 values
after downloading. The original local measured-result backups are retained.
Source RGB caches were released only with frozen-hash recovery ledgers; source
videos and weights are excluded from these result archives.

Restart snapshot: point4d-flight-resume-20261124, ID
lS6yyEWWvd3M00dMRJf3. Thunder reported READY after deletion. This preserves
one complete prepared execution environment; it does not turn an incomplete
comparison grid into a final result. Snapshot storage is billed separately.

Estimated final evaluation spend: $19.62; earlier collection: $20.25; combined
$39.87, excluding snapshot storage. These are estimates, not an invoice.
Restart tonight is authorized when requested; no GPU remains rented meanwhile.
A new physical GPU requires review of matched-device reference/comparison
completeness. Never silently mix timings from different UUIDs. Preserve the
saved attempts even if some comparisons must be repeated on the new device.

The remaining sections describe the pre-shutdown setup and recovery procedure.

## Start here

Repository: gardenialiu2/point4d-adaptive-context.
Use branch part-a/scheduler-validation-runtime and read
docs/SCHEDULER_VALIDATION_EXECUTION.md before changing the experiment.
The actual GPU runner checkout must remain clean at
afbd567597c5eca3eb9d18687cce925da9b10a58. Administrative controllers are deployed
outside that checkout. Never modify sources/, refit the supplied weights, look
at test scores before freezing, or merge into main.

Recovery archive (uploaded from the Mac):
https://drive.google.com/file/d/1QZoStefgLxomz_CiDxWPjJq92U9fIVz4/view

Size: 33496389 bytes. SHA256:
b64114b128779ba21ae9082ade5aa276963ce788c1bb9991a0410a9ea5063034.
Verify after downloading. It contains frozen-plan/partition records, the Mac's
coordinator for reference, and all locally backed-up artifacts/metadata from
the deleted failed worker. It contains no credentials, weights or source videos.
Mac paths in the archive are historical references, not cloud-accessible paths.

## Ownership and live state

These observations were checked on 2026-11-24 around 18:07 UTC. Refresh live
state; counts and instance IDs are not permanent. Match ID AND UUID before any
mutation or deletion. Do not touch another project's instances.

- Shard 0: ID 1, UUID 52b9io76, host 64.247.206.141, SSH port 40000.
  Last observed 31/54 completed measurements.
- Shard 2: ID 3, UUID p5t8fqme, host 198.145.126.210, SSH port 40005.
  Last observed 10/30 completed measurements.
- Shard 3: ID 4, UUID e8ca0agj, host 198.145.126.213, SSH port 40001.
  Last observed 10/30 completed measurements.
- Shard 1: UUID ryt0wvrh was deleted after verifying off-host backups. Its old
  ID 2 must NOT be assumed to identify the same machine. Three completed
  measurements and one failed attempt are retained in the recovery archive.

The failed attempt encountered `CUDA error: an illegal memory access was
encountered` during history_mlp-lambda-0.001 / ani16_new_ / repeat 2. The stack
is asynchronous and does not establish a root cause. Preserve the failure;
do not silently mark it complete or rerun into its output directory.

IMPORTANT: the Mac coordinator has entered its failure-handling path. It lets
the remaining shards finish, then backs up and deletes them; it will NOT freeze
or run tests from an incomplete grid. Recovery/orchestration must explicitly
handle this failure rather than assuming automatic successful completion.
The live-only progress counter drops the deleted shard's three saved runs;
use archived and live receipts when reporting all retained attempts.

## Files available on each live GPU

Root: /home/ubuntu/validation-task.

- repo/: clean measured checkout and scheduler-validation-grid/ model configs.
- .venv/: working Python/Torch environment.
- upstream/ and checkpoints/: pinned Point4D source and weights.
- data/full-data/: prepared full validation/test inputs, RGBs and frozen hashes.
- data/cohort/: original cohort contracts for isolation checks.
- frozen/: original global plan, jobs, run index and study contracts.
- shard-N/: assigned plan/jobs/index.
- parallel/shard-N/: status.json, receipts/, summary/ when finished.
- backup-spool/: immutable result bundles, *.ready.json, acks/.
- parallel_scheduler_grid.py: external administrative worker/controller.
- parallel-shard-N.log: controller log; receipt job logs retain inference errors.

Do not duplicate currently running model processes. Generate a new SSH key
inside the cloud environment and add only its public key to the exact owned
instances using the authenticated Thunder connection. Do not move the Mac's
private key, copy login tokens, or commit credentials. Check that the cloud
environment actually permits required network access; local connectors and
files are not automatically inherited.

## Transfer of control

1. Authenticate Thunder and backup storage in the cloud environment. Verify
   exact instance ownership and inspect each current worker/receipt.
2. Copy and verify every ready bundle to storage independent of the GPU. Keep
   matching job IDs, checksums, byte counts and immutable verified receipts.
   Raw states/passes, confidence, all attempts, costs, warmups and errors must
   remain available. The existing receive_policy_backups.py can serve as a
   receiver on an always-on host; its local destination must be backed by
   recoverable storage, not assumed permanent after a cloud task expires.
3. Demonstrate a fresh off-host backup acknowledgement before retiring the
   Mac receiver. Do not write conflicting acknowledgements from two receivers.
   Coordinate stopping the Mac supervisor before taking over deletion, since
   its failure path will delete each finished node after local verification.
4. Resume or safely replace the failed shard. If it uses a new physical GPU,
   rerun its complete matched fixed48 reference and all assigned comparisons
   on that GPU; do not mix saved measurements from the deleted GPU into the
   new device's reference. Retain those earlier measurements as extra attempts.
   Prepare everything before renting replacement compute. No completed run
   on a still-live assigned physical GPU should be rerun unnecessarily.
5. Require all 20 settings exactly once in a complete comparable grid. Audit
   each physical GPU's settings against its own full fixed48 reference. Freeze
   1.0x, 1.25x and 1.5x validation choices before any test tracking score.
   Choose lowest mean validation EPE under the runtime budget. Memory is
   reporting-only. Never choose lambda to manufacture mixed labels.
6. Run only the frozen primary setting and fixed48 on the original three test
   videos. ani12_new_f remains diagnostic-only, separate from the two validated
   scenes. Three repeats and separate warmups remain the declared protocol.
   Test overbudget results do not permit retuning.
7. Persist final raw results and metadata outside each GPU, verify checksums,
   then delete only its exact owned ID/UUID. Verify deletion in Thunder and
   report the remaining billable instances. Do not rely on killing Python or
   powering off Linux to stop Thunder billing.

User authorizes necessary compute without a cap, requests a flag when estimated
combined spending exceeds $50, and requires shutdown after work/backups finish.
Earlier collection estimate is $20.25. Evaluation estimate around 18:07 UTC
was $19.16, combined $39.41. Remaining three GPUs cost about $3.36/hour together.
Refresh estimates; these are not an invoice. Do not use the separate sweep's
budget or instances.

Share final validation table, frozen folder, test numbers and raw backup links
with the user; file access for Vivian (vivianhui@college.harvard.edu) is authorized.
Do not send email/messages automatically. Push only code/docs/small summaries
to the separate branch; never datasets, model weights or credentials.

## User-facing completion checks

Cloud tasks can be monitored from Codex on the user's phone after the environment
has been prepared and the same task opened. This does not establish that any
particular cloud task has the needed Thunder/Drive permissions or is running.
Tell the user it is safe to power off only after the cloud takeover is observed
working and backup/deletion no longer depend on the Mac.
