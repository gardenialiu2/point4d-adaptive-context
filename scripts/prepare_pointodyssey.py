"""Prepare one annotated development clip on the GPU machine, without image copying."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adaptive_point4d.contracts import GroundTruth, SequenceManifest


def world_to_camera(points, extrinsic):
    return np.asarray(points) @ extrinsic[:3, :3].T + extrinsic[:3, 3]


def farthest_indices(points, count):
    """Deterministic spatial sampling using initialization pixels only."""
    if len(points) < count:
        raise ValueError(f"Only {len(points)} initial queries available; need {count}")
    selected = [int(np.argmin(np.sum((points - points.mean(0)) ** 2, axis=1)))]
    distance = np.sum((points - points[selected[0]]) ** 2, axis=1)
    for _ in range(count - 1):
        distance[selected] = -1
        selected.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.sum((points - points[selected[-1]]) ** 2, axis=1))
    return np.asarray(selected)


def prepare(source, output, start=0, frames=200, queries=32, color=(38, 217, 66),
            *, lengths=(48, 64)):
    source, output = Path(source).resolve(), Path(output).resolve()
    lengths = tuple(lengths)
    if lengths not in ((48, 64), (32, 48, 64)):
        raise ValueError("Declare either legacy lengths 48 64 or three-way lengths 32 48 64")
    contract_version = "0.2" if lengths == (32, 48, 64) else "0.1"
    if output.exists():
        raise FileExistsError(output)
    with np.load(source / "anno.npz", allow_pickle=False) as z:
        end = start + frames
        if end > len(z["valids"]):
            raise ValueError("Requested clip extends beyond annotations")
        uv = z["trajs_2d"][start:end].copy()
        xyz = z["trajs_3d"][start:end].copy()
        valid, visible = z["valids"][start:end].copy(), z["visibs"][start:end].copy()
        K, E = z["intrinsics"][start:end].copy(), z["extrinsics"][start:end].copy()
    image = cv2.imread(str(source / f"rgbs/rgb_{start:05d}.jpg"))
    mask = cv2.imread(str(source / f"masks/mask_{start:05d}.png"))
    if image is None or mask is None:
        raise ValueError("Initial image/mask unavailable")
    h, w = image.shape[:2]
    for f in range(start, end):
        if not (source / f"rgbs/rgb_{f:05d}.jpg").is_file():
            raise ValueError(f"Missing RGB frame {f}")
    region = cv2.erode(np.all(mask == np.asarray(color), axis=-1).astype(np.uint8), np.ones((3, 3), np.uint8))
    inside = np.isfinite(uv[0]).all(1) & (uv[0, :, 0] >= 1) & (uv[0, :, 0] < w - 1) & (uv[0, :, 1] >= 1) & (uv[0, :, 1] < h - 1)
    initial = np.where(inside & valid[0] & visible[0] & np.isfinite(xyz[0]).all(1))[0]
    pixels = uv[0, initial].astype(int)
    initial = initial[region[pixels[:, 1], pixels[:, 0]] > 0]
    chosen = initial[farthest_indices(uv[0, initial], queries)]
    # Verify the documented world->camera convention against independent 2D labels.
    projection_errors = []
    for t in [0, frames // 2, frames - 1]:
        camera = world_to_camera(xyz[t, chosen], E[t])
        projection = camera @ K[t].T
        projected = projection[:, :2] / projection[:, 2:]
        ok = visible[t, chosen] & valid[t, chosen] & np.isfinite(projected).all(1)
        projection_errors.extend(np.linalg.norm(projected[ok] - uv[t, chosen][ok], axis=1).tolist())
    if not projection_errors or np.quantile(projection_errors, .95) > 2:
        raise ValueError("Annotation camera convention failed the 2px projection check")
    ids = [f"pointodyssey-{source.name}-p{int(i):05d}" for i in chosen]
    query_uv = uv[0, chosen] * np.asarray([518 / w, 294 / h])
    # Retain historical robot metadata while naming other source scenes correctly.
    object_prefix = "r4" if source.name == "r4_new_f" else source.name
    source_frames = list(range(start, end))
    sequence = f"pointodyssey-{source.name}-f{start:05d}-n{frames}"
    truth = GroundTruth(
        "0.1", sequence, "frame0_camera", source_frames, ids,
        world_to_camera(xyz[:, chosen], E[0]), visible[:, chosen], valid[:, chosen],
    )
    manifest = {
        "manifest_version": contract_version, "sequence_id": sequence,
        "scene_family_id": f"pointodyssey-{source.name}", "split": "train",
        "condition": "mixed_natural_occlusions", "example_origin": "selected_existing",
        "frame_ids": source_frames, "sampling_stride": 1,
        "input_height": 294, "input_width": 518,
        "queries": [{"query_id": i, "pixel_xy": q.tolist(), "object_id": f"{object_prefix}-segment-bgr-{color}"} for i, q in zip(ids, query_uv)],
        "annotation_path": "ground_truth.json", "coordinate_frame": "frame0_camera",
        "overlap": 8, "lengths": list(lengths),
        "development_only": True,
    }
    SequenceManifest.from_dict(manifest)
    runner = {
        "schema_version": 1, "sequence_id": sequence, "split": "train",
        "purpose": "annotated development pilot; selected existing sample, not a held-out benchmark",
        "input": str(source / "rgbs"), "start_frame": start, "frame_step": 1,
        "max_frames": frames, "image_hw": [294, 518],
        "queries": {"type": "explicit", "uv": query_uv.tolist(), "ids": ids},
    }
    vis = visible[:, chosen]
    events = int(np.sum((~vis[:-1]) & vis[1:]))
    report = {
        "contract_version": contract_version, "declared_lengths": list(lengths),
        "source_sequence": source.name, "source_frame_ids": [start, end - 1],
        "source_image_hw": [h, w], "mask_color_bgr": list(color),
        "queries": queries, "annotation_point_indices": chosen.tolist(),
        "query_selection": "initial visible/valid points in one eroded segmentation region, deterministic farthest-pixel sampling; no future prediction/error filtering",
        "world_to_anchor_camera": E[0].tolist(),
        "projection_error_median_pixels": float(np.median(projection_errors)),
        "projection_error_p95_pixels": float(np.quantile(projection_errors, .95)),
        "reappearance_events": events, "hidden_observations": int((~vis).sum()),
        "valid_observations": int(valid[:, chosen].sum()),
        "moving_points_over_5cm": int(np.sum(np.max(np.linalg.norm(xyz[:, chosen] - xyz[0, chosen], axis=-1), axis=0) > .05)),
        "annotation_sha256": hashlib.sha256((source / "anno.npz").read_bytes()).hexdigest(),
        "split_note": "Local development/train assignment only. Official sample split and pretrained model exposure are not established; do not claim held-out generalization.",
        "coordinate_note": "World trajectories transformed once by first selected frame extrinsic. Original-pixel query coordinates scaled to model resolution. No per-window ground-truth alignment.",
    }
    output.mkdir(parents=True)
    for name, payload in [("sequence_manifest.json", manifest), ("runner_manifest.json", runner), ("ground_truth.json", truth.to_dict()), ("preparation.json", report)]:
        (output / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--color", type=int, nargs=3, default=[38, 217, 66])
    parser.add_argument("--lengths", type=int, nargs="+", default=[48, 64],
                        help="Explicit action menu: legacy 48 64 or version 0.2 menu 32 48 64")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.start, args.frames, args.queries,
                             tuple(args.color), lengths=args.lengths), indent=2))
