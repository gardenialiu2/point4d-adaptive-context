# Part A: first fixed-48 baseline

## Current implementation status

Implemented: read-only hardware preflight, input/manifest validation, pinned frozen-backbone adapter, fixed-schedule runner, and output/provenance export. Local input/CLI checks pass. The first fixed-48 Point4D GPU smoke test completed on RTX A6000 and its arrays/manifest passed inspection; see [THUNDER_BASELINE.md](THUNDER_BASELINE.md). This establishes feasibility only for the documented 88-frame/two-query example. Fixed-64 feasibility, accuracy, and numerical equivalence to a separate upstream reference run remain unverified.

This first runner calls the inspected upstream `track_long_video` rather than replacing its chunk stitching. It records actual encoder windows with a temporary timing hook. It does not implement adaptive scheduling or paired state branching yet. Those follow one measured baseline.

The development machine is macOS ARM with no available CUDA device and approximately 4 GiB of free disk at inspection. Keep weights and full datasets on the research GPU machine. Thunder instance 0 (`yb6rivht`) was created with user approval in My Organization / main at $0.35/hour, then connected over SSH. Keep all checkpoints and example data there.

## Upstream findings

- Code revision: `4da8153711a4d37afbdea9cdc789db20ac9d3f4a` in [configs/upstream.json](../../configs/upstream.json).
- Upstream license: MIT, with bundled dependency licenses also applicable.
- Verified upstream requirements document Python 3.10, Torch 2.6.0, and CUDA 12.4. Actual Thunder driver/device compatibility must be checked before installation. The adapter currently requires CUDA and bf16 support.
- `LongTrackConfig` defaults to 48/8; the demo CLI defaults to 64/16. The baseline passes 48/8 explicitly.
- Returned predictions are trajectories and confidence in the first input frame's camera coordinates, at predicted scale. Do not interpret confidence as a calibrated visibility probability.
- The inspected long-video entry point does not export point visibility. Its fixed loop precomputes all windows and has no public state snapshot/restore API. Geometry can be exported with additional work, but the first smoke runner omits dense geometry to limit storage and overhead.
- Released weights are at `minsikj/point4d`, file `point4d_final.pt`. The download helper resolves the requested hub reference to an immutable revision and saves its SHA256 in ignored checkpoint storage. Actual size/access must be queried on Thunder; nothing has been downloaded locally.

Sources inspected: upstream `README.md`, `requirements.txt`, `pyproject.toml`, `LICENSE`, `point4d/loader.py`, `point4d/inference/longtrack.py`, geometry helpers, and demo/config files at that revision.

## Thunder sequence

Run from a checkout containing this working branch's files; they are not published by this implementation session. Keep the class's existing environments intact by using a separate Python 3.10 environment for this project.

1. Inspect the existing environment and GPU before installing or downloading anything:

   ```bash
   nvidia-smi
   python scripts/preflight.py
   ```

2. In the separate project environment, fetch the pinned upstream checkout and install its documented dependencies:

   ```bash
   mkdir -p third_party
   git clone https://github.com/point-4d/Point4D.git third_party/Point4D
   git -C third_party/Point4D checkout --detach 4da8153711a4d37afbdea9cdc789db20ac9d3f4a
   # Upstream requests nonexistent opencv-python==4.10.0.86.
   # The server also lacks GUI libraries; use the matching headless build.
   python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
   python -m pip install numpy==2.2.6 opencv-python-headless==4.10.0.84 einops==0.8.1 omegaconf==2.3.0 addict==2.4.0 pillow==11.3.0 pyyaml==6.0.3 huggingface_hub==0.36.0
   python -m pip install --no-deps -e third_party/Point4D
   python -m pip install --no-deps -e .
   python scripts/preflight.py
   ```

   Stop and resolve driver/CUDA/environment incompatibility if these checks fail. Do not change the baseline resolution or point count between settings to make a comparison fit.

3. Validate the bundled example and mask, then download weights on Thunder:

   ```bash
   python scripts/run_baseline.py --dry-run --output outputs/corridor-input-check
   python scripts/download_checkpoint.py
   ```

   The helper checks available disk against the remote file size before transferring it. Input dry runs load no model and produce no tracking predictions. Each output directory must be new.

4. Run one measured fixed-48 smoke test:

   ```bash
   python scripts/run_baseline.py --chunk-size 48 --output outputs/corridor-fixed48-smoke
   ```

   The example selects 88 frames, which gives two full 48-frame windows, 0–47 and 40–87. Masked sparse queries limit decoder work; they do not necessarily reduce backbone memory substantially. Record any OOM rather than claiming feasibility. This is a qualitative example without reference annotations, not an accuracy benchmark.

5. Inspect `run.json` and `tracks.npz` and pass the output to Part B. Next, reproduce on annotated synthetic data with explicit query IDs, then run the fixed-64 feasibility/comparison using identical inputs. Use `--warmup-runs 1` for later warmed timing and retain the separately reported warmup cost; the first smoke defaults to no warmup to avoid an extra GPU pass.

## Input contract v1

[configs/baseline-corridor.json](../../configs/baseline-corridor.json) is a concrete manifest example. Paths are relative to the manifest. `image_hw` is `[height, width]`. The runner accepts a video or a sorted image directory, and records original source frame indices separately from contiguous model indices. `max_frames=0` selects all remaining frames.

For annotated data, replace the grid query block with explicit first-selected-frame queries in resized model pixels:

```json
{"type": "explicit", "uv": [[120.0, 80.0], [200.0, 90.0]], "ids": [42, 107]}
```

IDs must be unique integer or string values. Part B supplies the mapping to valid reference trajectories and camera/scale conventions; the runner does not load ground truth or compute accuracy. The grid/mask option is for initial smoke testing.

## Output contract v1

`tracks.npz` contains `traj` (T,N,3), `conf` (T,N), `query_uv` (N,2), `query_ids` (N), `frame_ids` (T, original source indices), and `model_frame_ids` (T, contiguous zero-based indices). Load with `numpy.load(..., allow_pickle=False)`. All point outputs, including nonfinite failures, remain in the arrays.

`run.json` contains the input spec and processed-input/query hashes, source revision/dirty status, upstream commit and checkpoint SHA256, hardware/precision, actual windows, tracking runtime, peak CUDA allocated/reserved memory, encoded-frame count, and handoff count. Input preparation, model loading, warmup, and serialization have separate timings. Failed invocations retain a `failed` run record; dry runs use `inputs_validated_no_inference`.

FLOPs are unmeasured and explicitly null. Encoder synchronization adds timing overhead, applied identically to baseline settings. No FLOP-normalized claim follows from this smoke run. Further profiling and comparison of full video policies remain pending.

## Local checks

```bash
python -m pytest -q
python -m compileall -q src scripts tests
```

The tests verify input/frame/query identity, mask behavior, invalid input rejection, fixed-window endpoints, dry-run isolation, overwrite refusal, and failed-run records. They do not simulate or establish actual GPU tracking performance.
