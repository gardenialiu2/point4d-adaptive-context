"""Manifest-to-array boundary for the first fixed-schedule experiment."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def array_sha256(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(json.dumps(list(value.shape)).encode())
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def load_inputs(manifest_path):
    """Paths are relative to the manifest. Query pixels use resized input space."""
    manifest_path = Path(manifest_path).resolve()
    spec = json.loads(manifest_path.read_text())
    if spec.get("schema_version") != 1 or not spec.get("sequence_id"):
        raise ValueError("Manifest needs schema_version=1 and sequence_id")
    base = manifest_path.parent
    source = (base / spec["input"]).resolve()
    height, width = spec.get("image_hw", [294, 518])
    start = spec.get("start_frame", 0)
    step = spec.get("frame_step", 1)
    limit = spec.get("max_frames", 88)
    if (not all(isinstance(x, int) and not isinstance(x, bool)
                for x in [height, width, start, step, limit])
            or min(height, width, step) <= 0 or min(start, limit) < 0):
        raise ValueError("Invalid dimensions, start_frame, frame_step, or max_frames")
    frames, source_ids = [], []

    def append(frame, frame_id):
        if frame is None:
            raise ValueError(f"Unreadable source frame {frame_id}")
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        source_ids.append(frame_id)

    if source.is_dir():
        paths = sorted(p for p in source.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        chosen = list(range(start, len(paths), step))
        for index in chosen[:limit or None]:
            append(cv2.imread(str(paths[index])), index)
    else:
        if not source.is_file():
            raise FileNotFoundError(source)
        capture = cv2.VideoCapture(str(source))
        index = 0
        try:
            while not limit or len(frames) < limit:
                ok, frame = capture.read()
                if not ok:
                    break
                if index >= start and (index - start) % step == 0:
                    append(frame, index)
                index += 1
        finally:
            capture.release()
    if not frames:
        raise ValueError("No frames selected")
    images = np.stack(frames)
    query = spec["queries"]
    if query["type"] == "grid":
        stride, margin = query.get("stride", 64), query.get("margin", 8)
        if (not isinstance(stride, int) or not isinstance(margin, int)
                or stride <= 0 or margin < 0):
            raise ValueError("Invalid query stride or margin")
        yy, xx = np.meshgrid(np.arange(margin, height - margin, stride),
                             np.arange(margin, width - margin, stride), indexing="ij")
        uv = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
        ids = np.arange(len(uv), dtype=np.int64)
        if query.get("mask"):
            mask_path = (base / query["mask"]).resolve()
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Unreadable query mask: {mask_path}")
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            keep = mask[uv[:, 1].astype(int), uv[:, 0].astype(int)] > 0
            uv, ids = uv[keep], ids[keep]
    elif query["type"] == "explicit":
        uv = np.asarray(query["uv"], dtype=np.float32)
        ids = np.asarray(query["ids"])
    else:
        raise ValueError("queries.type must be grid or explicit")
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) == 0:
        raise ValueError("Queries must be a nonempty N x 2 array")
    if ids.ndim != 1 or len(ids) != len(uv) or ids.dtype.kind not in "iuUS":
        raise ValueError("Query IDs must be a matching integer/string vector")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Query IDs must be unique")
    if (not np.isfinite(uv).all() or (uv < 0).any()
            or (uv[:, 0] >= width).any() or (uv[:, 1] >= height).any()):
        raise ValueError("Query pixels must lie inside image_hw in resized pixel coordinates")
    info = {
        "spec": spec, "manifest_path": str(manifest_path), "source_path": str(source),
        "processed_images_sha256": array_sha256(images),
        "query_uv_sha256": array_sha256(uv), "query_ids_sha256": array_sha256(ids),
    }
    validate_prepared_input_hashes(info)
    return images, uv, ids, np.asarray(source_ids, dtype=np.int64), info


def validate_prepared_input_hashes(info):
    """Reject changed pixels, preprocessing or queries after input preparation."""
    bridge=info.get('spec',{}).get('input_bridge',{})
    for key in ('processed_images_sha256','query_uv_sha256','query_ids_sha256'):
        # The preparation roundtrip itself runs before these hashes are frozen.
        if key in bridge and info.get(key)!=bridge[key]:
            raise ValueError('prepared input identity changed: '+key+' (RGB/query hashes differ)')


def fixed_windows(frame_count, chunk_size=48, overlap=8):
    """Match pinned upstream's fixed schedule, with inclusive endpoints."""
    if frame_count < 1 or chunk_size <= overlap or overlap < 1:
        raise ValueError("Need frames and chunk_size > overlap >= 1")
    windows = []
    start = 0
    while True:
        end = min(start + chunk_size, frame_count) - 1
        windows.append({"start": start, "end": end, "length": end - start + 1})
        if end == frame_count - 1:
            return windows
        start += chunk_size - overlap
