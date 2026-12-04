# First Thunder fixed-48 smoke run

Lifecycle update: the later annotated pilot finished and instance0 was deleted with user approval, without a snapshot. The historical connection below is inactive. Source and experiment outputs are on the private `part-a/experiments` branch; see [current results and reconstruction](REAL_EXPERIMENTS.md).

Completed November 19, 2026 America/New_York (November 20 UTC). This is an execution smoke test, with no reference annotations or accuracy score.

## Connection and source

- Thunder: My Organization / main, instance 0, name `yb6rivht`, RTX A6000 48 GB, 6 vCPU, 48 GB RAM, 100 GB disk; approved displayed price $0.35/hour. Only this organization/workspace was visible before creation.
- Remote SSH: `ubuntu@216.81.200.240`, port `40000`. Dedicated connection files are stored outside Git under the user's `.thunder/point4d-yb6rivht/` directory; never commit or share its token/private key.
- Remote checkout: `/home/ubuntu/projects/point4d-adaptive-context`; environment `.venv`.
- Execution commit: `21eee23928691d800447271c65e7f79f1be15750`, a merge of local baseline `746f047` and GitHub main `820e22b`, preserving the proposal, paper, comments, and README links. No push or force-push occurred. The original local `part-a/baseline` branch was unchanged.
- Upstream: `4da8153711a4d37afbdea9cdc789db20ac9d3f4a`, clean. Checkpoint identity and output hashes are in `results/checks/thunder-fixed48-smoke.json`.

## Environment

Remote preflight found an idle A6000 with 49,140 MiB reported by nvidia-smi, about 98 GB free disk, and 47 GiB system RAM. Its base Python 3.12/Torch 2.12 environment was preserved. The separate environment uses Python 3.10.12, Torch 2.6.0+cu124, and bf16. About 88 GB disk remained after setup and the 5.40 GiB checkpoint download.

Two install corrections were required: upstream pins nonexistent `opencv-python==4.10.0.86`; the published 4.10 build is `4.10.0.84`. The remote image also lacks libGL, so the matching `opencv-python-headless==4.10.0.84` build was installed instead. Pinned upstream source was not edited. Editable installation used `--no-deps` to retain this explicit headless substitution; package metadata still names the desktop OpenCV distribution. Setup logs, corrected requirements, and a full environment freeze are retained under `outputs/setup/` remotely.

The console-linked and documentation-linked Mac CLI installers failed signature verification and were not run. The saved CLI access credential was expired. Its refresh attempt received a gateway rejection, so refresh-token validity was not established. An explicitly approved named API token and dedicated SSH key enabled direct SSH without a localhost OAuth callback. HTTP API requests use bearer authentication and a standard HTTP-client User-Agent.

## Commands and results

Run remotely from the project checkout with its existing environment:

```bash
.venv/bin/python scripts/preflight.py
.venv/bin/python scripts/run_baseline.py --dry-run --output outputs/NEW-input-check
.venv/bin/python scripts/run_baseline.py --chunk-size 48 --output outputs/NEW-fixed48-smoke
```

Each output path must be new. Weights already exist in remote `checkpoints/`; do not download them on the laptop. The completed run is `outputs/corridor-fixed48-smoke/`.

- 88 frames, two masked sparse queries, input resolution 294 × 518.
- Windows 0–47 and 40–87; 96 encoded frames and one handoff.
- No warmup. Tracking: 14.341 seconds; model loading: 58.723 seconds.
- Peak CUDA allocated: 23.486 GiB; reserved: 27.332 GiB.
- `traj` is float32 `(88, 2, 3)`; `conf` is float32 `(88, 2)`. All prediction values are finite; query IDs are unique; both frame-index arrays cover 0–87. Confidence is an uncalibrated score, not a visibility probability.
- Coordinates are the first selected frame's camera coordinates at predicted scale. FLOPs are unmeasured. No fixed-64 inference or accuracy evaluation was run.

The historical manifest reports `runner_dirty: true` because editable installation generated only untracked `src/adaptive_point4d.egg-info/`. `outputs/setup/source-provenance.json` verifies no tracked changes and confirms the implementation matches `746f047`. The historical manifest remains unchanged. The branch's ignore file now excludes future egg-info metadata.

## Handoff

Part B can load `tracks.npz` with `numpy.load(..., allow_pickle=False)` and use `run.json` plus `inspection.json` to audit IDs, coordinates, costs, and provenance. The bundled example has no ground truth; scoring needs a separately agreed annotated manifest/protocol.

Small outputs and logs (about 26 KB) were copied to the original local checkout under `outputs/thunder-yb6rivht/` and hash-checked. Weights and example data stayed on Thunder. The instance was left running with the environment/weights preserved; its displayed compute charge remains $0.35/hour until stopped or deleted through Thunder.
