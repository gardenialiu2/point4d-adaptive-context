# Longer-context GPU sweep results

Completed November 23, 2026. **Real GPU inference: 8 jobs, 8 warmups and 24 measured repetitions; no OOMs, failures or skips.** This is frozen-weight context extrapolation on two development clips, not training or held-out adaptive-policy validation.

Fixed96 produced the lowest error for the robot. Person fixed128 was slightly lower-error than fixed96 (0.000084 m difference, about 0.13%), with higher runtime and memory. Fixed96 is a useful descriptive tradeoff on these two clips, not a validated universal optimum.

## Matched A100 results

Error is the mean existing-scorer EPE across three repetitions; runtime is the median tracking time. Memory is the maximum peak across measured repetitions, in GiB. Positive error reduction means improvement against this session's same-physical-GPU fixed64 control.

| Clip | Context | Error (m) | Error reduction vs 64 | Runtime (s) | Runtime vs 64 | Peak allocated (GiB) | Peak reserved (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Robot | 64 | 0.558529 | 0.00% | 14.556 | 1.000× | 29.507 | 33.803 |
| Robot | 80 | 0.526521 | 5.73% | 15.132 | 1.040× | 35.493 | 42.699 |
| Robot | 96 | 0.444086 | 20.49% | 16.299 | 1.120× | 41.511 | 45.945 |
| Robot | 128 | 0.527151 | 5.62% | 16.833 | 1.156× | 44.389 | 48.252 |
| Person | 64 | 0.092900 | 0.00% | 14.719 | 1.000× | 29.507 | 33.803 |
| Person | 80 | 0.070711 | 23.88% | 15.084 | 1.025× | 35.493 | 42.699 |
| Person | 96 | 0.062873 | 32.32% | 16.381 | 1.113× | 41.511 | 45.945 |
| Person | 128 | 0.062789 | 32.41% | 16.825 | 1.143× | 44.389 | 48.252 |

The three error values within each job were identical at the recorded precision. Repeats characterize execution timing, not independent scene samples or generalization uncertainty. Runtime includes the existing encode-hook synchronization and excludes model loading, serialization and setup. Warmup costs and all per-pass schedules remain in the raw records. FLOPs were not measured. The prior A6000 runtimes are not the control.

## Protocol and provenance

- Original robot `r4_new_f` and person `scene_d78_0318_3rd`, first 200 frames, original 32 queries, 294×518 resolution, overlap 8, seed 0. One warmup and three measurements per clip/context, each job in a fresh process.
- NVIDIA A100-SXM4-80GB, UUID `GPU-c039d1f4-3386-5bf9-af21-5b9a023be535`; Thunder task instance `1 / uaxltnur`. Protected other-project instance `0 / sw4jeb5t` was never accessed or modified.
- Python 3.10 / Torch 2.6.0+cu124; pinned upstream `4da8153711a4d37afbdea9cdc789db20ac9d3f4a`. Frozen weights SHA256 `dacdabdd8678da9f247f6ac51aefcd1771a94af4b677166a5683b6971c4950cb`.
- Both original annotation, preparation, sequence-manifest and ground-truth hashes matched the frozen preparation records. Loaded RGB/query hashes matched the original fixed64 inputs. No input selection was changed after observing errors.
- Remote source used base `fd110476328587be0edc17f44a38962cda57569d` plus the four reviewed files backed up at GitHub commit `a391ca71eb391bc2f9007a485f06c3ae0ec3d633`. Its `source_dirty=true` is explicit; executed source hashes and the exact four files are archived. No hidden clean-commit claim is made.
- The existing scorer and frozen backbone were unchanged. All jobs passed expected output shapes, actual chunk schedules, finite predictions and full prediction coverage checks.

## Backup and shutdown

All 63 payload files were downloaded and hash-verified before deletion. The archive includes all 24 prediction NPZs, scores, warmup and measured costs, logs, source snapshots, environment freeze and restore identities. It excludes credentials, datasets and weights.

Full local raw archive: `outputs/context-lifecycle/context-sweep-uaxltnur.tar.gz` (2,288,542 bytes). SHA256: `918dcfe875397b2ddd94f1261b320f581e4cece0cd574fb30e1fb055d7aa96de`. The extracted copy is under `outputs/context-lifecycle/downloaded/`. Raw predictions are retained locally; only scripts, documentation and small summaries/audit receipts are uploaded to the authorized GitHub branch.

The local audit verified 42 sweep-manifest hashes, all 24 NPZ shapes/finiteness, three repetitions per job, summary aggregation and matched frozen hardware/checkpoint identities. This local audit does not load ground truth or rerun GPU inference. The 258 passing CPU tests remain separate preparation evidence.

Deletion was accepted at 21:18:16 UTC, after verified backup and renewed user authorization following a cancelled approval prompt. A subsequent instance listing showed only protected instance 0. No task resources or paid snapshots remain. Conservative estimate: 21 minutes at $1.12/hour including a 100-GB storage allowance = **$0.392**, below the $5 total cap; this is not an invoice.

Machine-readable results: [summary](../results/long-context-sweep-summary.json), [audit](../results/long-context-sweep-audit.json), [shutdown](../results/long-context-sweep-shutdown.json). Local figures: `results/long-context-sweep-figures/context-sweep.png` and `.pdf`, reproducible with `scripts/plot_context_sweep.py`.
