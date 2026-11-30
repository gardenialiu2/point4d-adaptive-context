# Complete validation lambda sweep — November 29, 2026

All **76 measured video runs completed with zero failures**: 38 settings on
each of two frozen validation videos. Every run passed artifact, scoring,
runtime and memory audits. Restoring the final snapshot and repeating the
audit reproduced `comparison.json` byte for byte.

## Tables

- [validation-table.csv](validation-table.csv): 38 unique settings, with clear
  metric names and one row per actual scheduler–lambda setting or fixed control.
- [per-video.csv](per-video.csv): all 76 individual video measurements.
- [comparison.csv](comparison.csv): the original audited 60-row comparison grid,
  showing all six models at each penalty-family/lambda grid point. Fixed
  controls and zero-penalty runs are reused across grid rows; these are not
  additional measurements. A lambda on a fixed-control row identifies its
  comparison group, not a parameter used by that control.
- [comparison.json](comparison.json): the complete machine-readable report,
  including all 76 artifact audits and matched-device comparisons.
- [declaration.json](declaration.json), [host-preparation.json](host-preparation.json),
  [supervisor.json](supervisor.json), and [provenance.json](provenance.json)
  record the frozen setup, execution, and audit evidence.

The CSV is also available in [Drive](https://drive.google.com/file/d/1PlXir9H-O2BjQSJgiKNIuI6gmGs271EP/view).

## Settings and inputs

Four supplied all-new-target schedulers were evaluated without refitting:
`linear`, `mlp`, `history_mlp`, and `history_tree`. The Vivian model package
comes from commit `4648f9d21ee6f6e3c99c3bc98324efccc9b8273b` and uses
88 training rows, excluding r0. The measured runtime source is frozen at
`b1e1130b4796990e6d0e955520e32f58f69e4540`.

- Memory penalty: lambda = 0, 0.001, 0.01, 0.05, 0.1, in meters/GiB.
- Runtime-table penalty: lambda = 0, 0.01, 0.05, 0.1, 0.5, in meters/second.
- Lambda zero is measured once per learned model and reused in both families.
- Fixed 48 and Fixed 64 are shared controls and have no lambda parameter.

The videos are `ani1_new_f` (1,439 frames) and `ani16_new_` (1,515 frames),
with 32 frozen queries each, 294 × 518 inputs, and overlap 8. Each entire
video's settings and both controls ran serially on the same physical A100;
the two videos ran in parallel on separate GPUs.

There is one measured pass per setting/video and no separate warmup runs.
All policies begin at length 48. Learned policies include four initial
fixed-48 chunks to obtain measured history features; these chunks are part
of the measured video. Fixed 64 switches to 64 after the initial 48.

## Metric definitions

- **Error (`error_epe_m`)**: full-video 3D EPE in meters using the scorer's
  whole-video median scale. The aggregate is the equal-video mean.
- **Runtime (`runtime_total_s`)**: sum of the two measured video runtimes,
  representing GPU work rather than parallel batch elapsed time. Policy
  execution, feature computation and decisions are included; model loading,
  input preparation and final export are excluded. First-use startup inside
  the timed window is included. In the original `comparison.csv`, use
  `runtime_total_video_medians_s` for this total; its other timing statistics
  summarize different videos, not repeated trials.
- **Average GPU memory**: time-weighted sampled live PyTorch allocated memory
  during measured execution, including the resident model. The aggregate
  weights videos by their measured duration. Reserved memory is separate.
- **Peak GPU memory**: maximum allocator peak on any one policy GPU across
  the measured videos/passes. Concurrent GPU memory is not summed.

One pass does not estimate repeat-to-repeat variation. These results support
human selection of scheduler–lambda pairs. No automatic runtime budget,
winner selection, or test evaluation has been applied.

The original two-GPU instance was deleted after its READY final snapshot,
before the requested 11 PM Eastern cutoff. Raw predictions and journals are
kept in backup storage rather than Git.

## Raw backup

The restored raw data passed all 76 audits again. The exported archive's
6,275 members were verified locally, and every uploaded backup part was
independently downloaded from Drive and matched by SHA256.

[raw-backup-manifest.json](raw-backup-manifest.json) lists the four parts,
their Drive links, byte sizes, hashes, and readback verification times.
Download them using the exact names in the manifest, then concatenate in
order to recover `validation-final-export.tar.gz`:

```sh
cat validation-raw.part-001 validation-raw.part-002 validation-raw.part-003 validation-raw.part-004 > validation-final-export.tar.gz
shasum -a 256 validation-final-export.tar.gz
```

The expected archive SHA256 is
`6e7db7b28692c01d8c1cae9866040263b34b22fd21cf54a8baa95ce5b93ed1bb`.
The [full member receipt](https://drive.google.com/file/d/1L1N08Z-AVxIwntGrq58wTWm7Dsrtsguk/view)
contains individual member hashes. The archive also embeds its member
manifest. All files are in the [backup folder](https://drive.google.com/drive/folders/1ZBqtcZFnQvaj2mpfkIUkmauvUpaPnwlS).

The temporary export instance and the three task-created snapshots were
deleted after verification. The historical November 24 snapshot was retained.
