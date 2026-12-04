"""Branchable execution of the pinned Point4D chunk loop.

Snapshots contain CPU arrays and the original appearance descriptor, never a
backbone KV cache. A pass encodes fresh geometry, aligns it independently to the
incoming overlap, and re-queries the prediction at that same handoff frame.
The pinned upstream helpers perform encoding, decoding, and Sim(3) estimation.

The smooth overlap follows upstream: after a non-final pass, the last eight
frames remain provisional. Advancing never revises the committed prefix.
Callers choose which returned snapshot to keep; evaluating a candidate has no
commit side effect. GPU execution is serial within one session.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
import time
from typing import Any, Mapping

import numpy as np

from adaptive_point4d.contracts import SIX_WAY_LENGTHS


def _frozen_array(value: Any) -> np.ndarray:
    """An array backed by immutable bytes; writeability cannot be re-enabled."""
    a = np.ascontiguousarray(value)
    if a.dtype.hasobject:
        raise TypeError("Snapshot arrays must not contain Python objects")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _apply(points, transform):
    scale, rotation, translation = transform
    return scale * (points @ rotation.T) + translation


def _invert(transform):
    scale, rotation, translation = transform
    inverse_scale = 1.0 / max(scale, 1e-12)
    inverse_rotation = rotation.T
    return inverse_scale, inverse_rotation, -inverse_scale * inverse_rotation @ translation


def _compose(first, second):
    c1, r1, t1 = first
    c2, r2, t2 = second
    return c2 * c1, r2 @ r1, c2 * r2 @ t1 + t2


def _frozen_transform(transform):
    c, r, t = transform
    if not np.isfinite(c) or c <= 0 or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError("Alignment must be a finite positive similarity transform")
    return float(c), _frozen_array(r), _frozen_array(t)


@dataclass(frozen=True)
class Appearance:
    """Losslessly represent CPU float/bfloat descriptors without mutable tensors."""

    values: np.ndarray
    dtype: str = "float32"

    def __post_init__(self):
        object.__setattr__(self, "values", _frozen_array(self.values))


@dataclass(frozen=True)
class ChunkPass:
    start: int
    end: int
    length: int
    requested_length: int
    terminal: bool
    traj_global: np.ndarray
    pred_local: np.ndarray
    confidence: np.ndarray
    costs: Mapping[str, Any]
    input_state_id: str

    def __post_init__(self):
        for name in ("traj_global", "pred_local", "confidence"):
            object.__setattr__(self, name, _frozen_array(getattr(self, name)))
        object.__setattr__(self, "costs", MappingProxyType(dict(self.costs)))


@dataclass(frozen=True)
class TrackerSnapshot:
    state_id: str
    session_id: str
    start_frame: int
    end_frame: int
    frame_count: int
    overlap: int
    traj: np.ndarray
    conf: np.ndarray
    passes: tuple[ChunkPass, ...]
    appearance: Appearance
    transform: tuple
    overlap_geometry: np.ndarray

    def __post_init__(self):
        for name in ("traj", "conf", "overlap_geometry"):
            object.__setattr__(self, name, _frozen_array(getattr(self, name)))
        object.__setattr__(self, "passes", tuple(self.passes))
        object.__setattr__(self, "transform", _frozen_transform(self.transform))

    @property
    def is_complete(self) -> bool:
        return self.end_frame == self.frame_count - 1

    @property
    def committed_until(self) -> int:
        return self.end_frame if self.is_complete else self.end_frame - self.overlap

    @property
    def frames(self) -> tuple[int, ...]:
        return tuple(range(self.end_frame + 1))

    @property
    def windows(self) -> tuple[dict, ...]:
        return tuple({"start": p.start, "end": p.end, "length": p.length,
                      "terminal": p.terminal} for p in self.passes)


class Point4DBackend:
    """Thin bridge to the inspected upstream implementation; imports CUDA lazily."""

    measured = True

    def __init__(self, model, images, query_uv, overlap=8, cfg=None, device=None):
        import torch
        from point4d.inference import longtrack

        self.torch = torch
        self.lt = longtrack
        self.model = model
        self.images = images
        self.device = device or next(model.parameters()).device
        self.cfg = cfg or longtrack.LongTrackConfig(
            overlap=overlap, image_hw=tuple(images.shape[1:3]))
        if self.cfg.overlap != overlap:
            raise ValueError("Config overlap differs from session overlap")
        if self.device.type != "cuda":
            raise RuntimeError("The real Point4D backend requires CUDA")
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Use a frozen model in eval mode")
        self.overlap_strategy = self.cfg.overlap_strategy
        if self.overlap_strategy not in {"smooth", "prefer_last"}:
            raise ValueError("Unsupported overlap strategy")
        self.grid = longtrack.alignment_grid(*self.cfg.image_hw, self.cfg.n_align_points)

    def context(self):
        return self.torch.no_grad()

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)

    def reset_peak_memory(self):
        self.torch.cuda.reset_peak_memory_stats(self.device)

    def memory(self):
        return {"peak_cuda_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
                "peak_cuda_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device)}

    def encode(self, frames):
        return self.lt._encode_chunk(self.model, self.images, list(frames), self.cfg, self.device)

    def lift(self, cache, uv):
        return self.lt.unproject_uv(cache, uv[:, 0], uv[:, 1], 0, self.device)

    def geometry(self, cache, local_frames):
        points = []
        for index in local_frames:
            xyz = self.lt.unproject_uv(cache, self.grid[:, 0], self.grid[:, 1], index,
                                       self.device)
            points.append(self.lt.to_frame0(xyz, cache, index))
        return np.concatenate(points, axis=0)

    def align(self, old_points, new_points):
        return self.lt._chunk_sim3(old_points, new_points, self.cfg.confidence_percentile)

    def project(self, xyz, cache):
        intrinsics = cache["predictions"]["intrinsics"][0, 0].cpu().numpy()
        uv = self.lt.project_to_uv(xyz, intrinsics)
        uv[:, 0] = np.clip(uv[:, 0], 0, self.cfg.image_hw[1] - 1)
        uv[:, 1] = np.clip(uv[:, 1], 0, self.cfg.image_hw[0] - 1)
        return uv

    def decode(self, cache, xyz, uv, n_local, appearance):
        scale = cache["scale"]
        queries, uvs = self.lt._build_queries(xyz / scale, uv, n_local)
        if appearance is None:
            points, confidence, patch = self.lt._decode(
                self.model, cache, queries, uvs, self.device, self.cfg, return_patch_emb=True)
            patch = patch[:, :len(xyz), :].detach().cpu()
            appearance = Appearance(patch.float().numpy(), str(patch.dtype).split(".")[-1])
        else:
            patch = self.torch.from_numpy(np.array(appearance.values, copy=True))
            patch = patch.to(dtype=getattr(self.torch, appearance.dtype))
            tiled = patch.repeat(1, n_local, 1).to(self.device)
            points, confidence = self.lt._decode(
                self.model, cache, queries, uvs, self.device, self.cfg, cached_patch_emb=tiled)
        return (points.reshape(n_local, len(xyz), 3) * scale,
                confidence.reshape(n_local, len(xyz)), appearance)

    def release(self, cache):
        # Session deletes its only remaining reference immediately afterwards.
        pass


class TrackerSession:
    """Serial, independently branchable passes over one immutable input video.

    ``backend`` is injectable for deterministic CPU contract tests. Its methods
    mirror Point4DBackend, and ``measured`` must be explicitly true before costs
    can be labeled real GPU measurements. Source-frame IDs are owned by the
    caller: every index here is a contiguous model-frame index.
    """

    def __init__(self, model, images, query_uv, overlap=8, *, backend=None, cfg=None,
                 device=None, query_xyz=None):
        if overlap != 8:
            raise ValueError("This experiment fixes overlap at eight frames")
        self.images = _frozen_array(images)
        self.query_uv = _frozen_array(np.asarray(query_uv, dtype=np.float32))
        if self.images.ndim != 4 or self.images.shape[-1] != 3 or len(self.images) == 0:
            raise ValueError("images must be a nonempty T x H x W x 3 array")
        if self.query_uv.ndim != 2 or self.query_uv.shape[1] != 2 or not len(self.query_uv):
            raise ValueError("query_uv must be a nonempty N x 2 array")
        if not np.isfinite(self.query_uv).all():
            raise ValueError("Query pixels must be finite")
        self.frame_count, self.query_count = len(self.images), len(self.query_uv)
        self.overlap = overlap
        self.query_xyz = None if query_xyz is None else _frozen_array(
            np.asarray(query_xyz, dtype=np.float32))
        if self.query_xyz is not None and self.query_xyz.shape != (self.query_count, 3):
            raise ValueError("query_xyz must be N x 3")
        self.backend = backend or Point4DBackend(model, self.images, self.query_uv,
                                                 overlap, cfg, device)
        self.overlap_strategy = getattr(self.backend, "overlap_strategy", "smooth")
        if self.overlap_strategy not in {"smooth", "prefer_last"}:
            raise ValueError("Unsupported overlap strategy")
        digest = hashlib.sha256()
        for array in (self.images, self.query_uv, self.query_xyz):
            if array is not None:
                digest.update(str(array.dtype).encode())
                digest.update(json.dumps(list(array.shape)).encode())
                digest.update(array.tobytes())
        # A snapshot is local to this loaded model/backend instance, even if
        # another session happens to contain identical image bytes.
        digest.update(f"{id(self)}:{id(self.backend)}:{self.overlap_strategy}".encode())
        self.session_id = digest.hexdigest()

    def initial(self, length=48) -> TrackerSnapshot:
        return self.advance(None, length)

    def advance(self, snapshot: TrackerSnapshot | None, length: int) -> TrackerSnapshot:
        if isinstance(length, bool) or length not in SIX_WAY_LENGTHS:
            raise ValueError("Chunk length must be 32, 48, 64, 80, 96, or 128")
        if snapshot is not None:
            if snapshot.session_id != self.session_id:
                raise ValueError("Snapshot belongs to a different tracker session")
            if snapshot.is_complete:
                raise ValueError("Cannot advance a completed video")
            start = snapshot.end_frame - self.overlap + 1
        else:
            start = 0
        end = min(start + length, self.frame_count) - 1
        if snapshot is not None and end <= snapshot.end_frame:
            raise ValueError("Candidate makes no forward progress")
        frames = tuple(range(start, end + 1))
        n_local = len(frames)
        backend = self.backend
        context = backend.context() if hasattr(backend, "context") else nullcontext()
        backend.synchronize()
        backend.reset_peak_memory()
        began = time.perf_counter()
        with context:
            encode_start = time.perf_counter()
            cache = backend.encode(frames)
            backend.synchronize()
            encode_seconds = time.perf_counter() - encode_start
            try:
                if snapshot is None:
                    xyz = (np.array(self.query_xyz, copy=True) if self.query_xyz is not None
                           else backend.lift(cache, np.array(self.query_uv, copy=True)))
                    uv = np.array(self.query_uv, copy=True)
                    transform = (1.0, np.eye(3, dtype=np.float32),
                                 np.zeros(3, dtype=np.float32))
                    appearance = None
                else:
                    n_overlap = min(self.overlap, n_local)
                    new_geometry = backend.geometry(cache, range(n_overlap))
                    local_transform = backend.align(
                        np.array(snapshot.overlap_geometry, copy=True), new_geometry)
                    old_pass = snapshot.passes[-1]
                    local_handoff_index = start - old_pass.start
                    # The query is the unblended prediction at the exact same
                    # timestamp, in the old chunk's own frame-0 coordinates.
                    xyz = _apply(old_pass.pred_local[local_handoff_index], local_transform)
                    uv = backend.project(xyz, cache)
                    transform = _compose(snapshot.transform, local_transform)
                    appearance = snapshot.appearance
                pred, confidence, appearance = backend.decode(
                    cache, xyz, uv, n_local, appearance)
                pred, confidence = np.asarray(pred), np.asarray(confidence)
                if pred.shape != (n_local, self.query_count, 3):
                    raise RuntimeError("Unexpected decoded trajectory shape")
                if confidence.shape != (n_local, self.query_count):
                    raise RuntimeError("Unexpected decoded confidence shape")
                if not isinstance(appearance, Appearance):
                    raise TypeError("Backend must return an immutable Appearance")
                global_traj = _apply(pred, _invert(transform))
                tail_start = max(0, n_local - self.overlap)
                geometry = backend.geometry(cache, range(tail_start, n_local))
            finally:
                backend.release(cache)
                del cache

        traj = np.full((end + 1, self.query_count, 3), np.nan, dtype=np.float32)
        conf = np.full((end + 1, self.query_count), np.nan, dtype=np.float32)
        if snapshot is not None:
            traj[:snapshot.end_frame + 1] = snapshot.traj
            conf[:snapshot.end_frame + 1] = snapshot.conf
        for local, frame in enumerate(frames):
            # Retain upstream's sentinel and blending arithmetic exactly.
            if np.isnan(traj[frame, 0, 0]) or self.overlap_strategy == "prefer_last":
                traj[frame], conf[frame] = global_traj[local], confidence[local]
            else:
                weight = local / max(self.overlap - 1, 1)
                traj[frame] = (1 - weight) * traj[frame] + weight * global_traj[local]
                conf[frame] = (1 - weight) * conf[frame] + weight * confidence[local]
        if snapshot is not None:
            committed = snapshot.committed_until + 1
            if (not np.array_equal(traj[:committed], snapshot.traj[:committed], equal_nan=True)
                    or not np.array_equal(conf[:committed], snapshot.conf[:committed], equal_nan=True)):
                raise RuntimeError("Candidate revised the committed prefix")
        backend.synchronize()
        costs = {"runtime_s": time.perf_counter() - began,
                 "encode_seconds": encode_seconds, "encoded_frames": n_local,
                 "n_passes": 1, "measured": bool(getattr(backend, "measured", False)),
                 "flops": None, **backend.memory(),
                 "timing_notes": "Includes alignment, decoding, CPU overlap geometry snapshot, "
                                 "stitching and synchronization; excludes model loading."}
        incoming_id = snapshot.state_id if snapshot is not None else "initial"
        chunk_pass = ChunkPass(start, end, n_local, length, n_local < length,
                               global_traj, pred, confidence, costs, incoming_id)
        passes = (snapshot.passes if snapshot is not None else ()) + (chunk_pass,)
        digest = hashlib.sha256()
        digest.update(self.session_id.encode())
        digest.update(incoming_id.encode())
        digest.update(str(length).encode())
        digest.update(traj.tobytes())
        digest.update(conf.tobytes())
        return TrackerSnapshot(digest.hexdigest(), self.session_id, start, end,
                               self.frame_count, self.overlap, traj, conf, passes,
                               appearance, transform, geometry)
