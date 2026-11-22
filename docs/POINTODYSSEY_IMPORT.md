# Registering new PointOdyssey annotations

Use this on the remote data machine. Do not download real annotations/images or weights to the space-constrained laptop. This importer writes the Part B sequence/ground-truth contracts and an auditable preparation note; it does not download data or assign scene splits. The new RGB bridge now produces the separate input manifest required by the GPU runner; use [PART_A_READY_TO_RUN.md](PART_A_READY_TO_RUN.md) for that step and the global study freeze.

Example for a predeclared validation scene, using a new output directory:

```sh
python3 scripts/import_pointodyssey.py \
  --annotation /remote/data/NEW_SCENE/anno.npz \
  --initial-rgb /remote/data/NEW_SCENE/rgbs/rgb_00000.jpg \
  --out /remote/prepared/NEW_SCENE \
  --sequence-id NEW_SCENE --scene-family NEW_FAMILY --split val \
  --lengths 32 48 64 --max-frames 200 --max-points 32
```

The default source coordinate convention is world coordinates. The importer requires finite rigid world-to-camera extrinsics and transforms all selected tracks once through the first selected camera. With intrinsics present, it checks every initial selected query against source 2D pixels (maximum error 2 px), plus the selected visible/valid observations across time (p95 tolerance 2 px). A long clip cannot dilute a bad starting query. Missing intrinsics are recorded as unverified, not passed. A representative real-data registration/projection check is still required before inference.

Original image dimensions come from the initial RGB (the sibling `rgbs/rgb_00000.jpg` is the default), or explicit `--source-image-hw HEIGHT WIDTH`. If both are available they must agree. Query points must be visible, valid, finite, in front of the camera and inside this image at the initial selected frame before motion ranking. Their initial pixels are scaled to the declared 518×294 model space. No later pixel or `(0,0)` placeholder replaces a bad initial query. Original annotation point IDs and strided source frame IDs are preserved.

Already-registered annotations require explicit `--source-coordinates frame0_camera`; this is an assertion by the producer, not a repair for missing world calibration. Calibration still receives applicable validation. NPZ loading disables pickle. Malformed layouts/flags/calibration or invalid contracts fail before output-directory creation. Existing destinations are refused even if empty; use a fresh directory rather than replacing frozen artifacts.

Default lengths remain legacy `48 64` with manifest version `0.1`. Explicit `--lengths 32 48 64` emits manifest version `0.2`; ground truth stays `0.1` in both cases. `--frame-stride` preserves source indices; `--max-frames 0` selects all strided observations. The output files are `sequence_manifest.json`, `ground_truth.json` and `occlusion_note.json`, including annotation hash, source dimensions, point/frame selection and projection scope.

Point selection is an offline motion-ranked group, **not a verified single object**. For an object-specific experiment, freeze the intended mask/group selection separately; the original tested `scripts/prepare_pointodyssey.py` remains unchanged for the completed pilot. Occlusion duration is descriptive in sampled observations, under `mixed_natural_occlusions`. A duration does not prove a boundary-specific 64-only reappearance or useful scheduler label. Real split isolation and policy-feature leakage checks remain experiment-level obligations.
