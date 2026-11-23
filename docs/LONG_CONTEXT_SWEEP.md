# Longer-context development diagnostic

Completed November 23, 2026. **All 8 GPU jobs and 24 measurements completed.**
See [actual results and shutdown](LONG_CONTEXT_RESULTS.md). Existing 32/48/64
results, contracts, scheduler menu and validation protocol are unchanged.

Question: do fixed 80/96/128-frame chunks improve on fixed64 on the original
two pilot clips? These lengths exceed the documented 16–64-frame training
range. This is context extrapolation, not a held-out adaptive-policy result.

`scripts/run_context_sweep.py` runs fixed64 again on the same new GPU, followed
by 80, 96 and 128. Every length/clip gets a fresh process, one warmup and three
measurements (24 measured runs if all fit). Weights, resolution, query pixels,
frame IDs, overlap eight and scoring stay fixed. The script checks original
RGB/query/GT hashes from the saved development archive before loading the model.
Scores use the existing `score_prediction` implementation, without relabelling
long windows as version 0.2 scheduler results.

OOM or another failed length is retained and blocks larger lengths for that
clip. The other clip may proceed. No automatic resolution/query reduction or
new GPU purchase occurs. The wall-time cap only bounds the batch; it does not
delete or stop a billed host. Reserve separate time for archive and shutdown.

Restore on a fresh, separately authorized Linux GPU instance with
`bash scripts/restore_thunder.sh`. Restoration now includes both original
sequences, the saved mask colors, and exact preparation/annotation/GT hashes.
Loaded RGB/query hashes are checked against the original fixed64 run, and the
checkpoint is checked before model loading. Restore logs go to
`outputs/context-restore/`; datasets and weights stay on the remote host.

After restoration:

```sh
.venv/bin/python scripts/run_context_sweep.py \
  --r4 data/prepared/session3-r4 --d78 data/prepared/session3-d78 \
  --output outputs/context-sweep --execute --max-seconds 2700
```

Without `--execute`, only a plan is written; no model, data, or compute host is
loaded or created. Prepared clip folders need `runner_manifest.json` and
`ground_truth.json`; restore via the original development preparation with the
same masks and selection, not the new independent-study importer.

Retain `sweep.json`, every job's `run.json`, prediction NPZs, logs, checksums,
hardware/environment/source/checkpoint identities, and failed attempts. Compare
runtime only to the new same-hardware64 control. Existing A6000 runtimes are
historical measurements and are not a matched A100 reference.

## Historical preflight (resolved during execution)

Thunder MCP successfully listed instances, specs, prices, availability and
quotas. A100 80GB (`a100xl_x1`) is available at $1.09/hour; A6000 is unavailable.
The only existing instance is `0 / sw4jeb5t`, owned by another project: never
run commands on it, modify it or delete it. No instance has been created for
this sweep and no GPU experiment has run.

The user authorized a total $5 cap, including setup and cleanup. Use the base
8-vCPU/100-GB configuration, no paid snapshot, and reserve at least 30 minutes
for verified result download and deletion. At $1.09/hour, a conservative
four-hour total window costs $4.36 before any additional charges; account for
any quoted storage/CPU fees before creation. Start the 2700-second sweep only
with sufficient lifecycle time remaining. Delete only the newly recorded task
instance after verifying the backup; account listings can still contain the
protected other-project instance afterwards.

MCP exposes `run_command`, but actual remote execution cannot be tested before
creation without an accessible permitted instance. The user was asked whether
to supply a test host or permit immediate access testing on the new separate
instance, with deletion if that test fails. The user subsequently authorized immediate access testing on a new separate
instance. MCP execution passed, both inputs were restored, and the complete
sweep ran. The instance was deleted after verified backup; see the results.

Review retained checkpoint verification before model loading and the timeout/
hard-exit handling that preserves partial records and blocks only the failed
clip. Seed 0 is reset immediately before warmup and each measurement, including
Python, NumPy and Torch. CPU tests and mocked orchestration are preparation,
not GPU validation. All historical results remain unchanged.
