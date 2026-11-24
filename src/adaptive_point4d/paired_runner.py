"""Collect independent 48/64 continuations from one predicted tracker snapshot.

Model indices are local to the selected clip. Contract exports retain original
source frame IDs; v0.1's inclusive windows require consecutive source frames.
Ground-truth files are never opened by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from adaptive_point4d.contracts import (
    ChunkResult, ChunkWindow, CostRecord, PairedRecord, SequenceManifest,
    validate_chunk_result, validate_manifest, validate_paired_record,
)


def validate_execution_inputs(images, query_uv, query_ids, source_frame_ids,
                              manifest: SequenceManifest) -> list[int]:
    """Require the scorer and tracker to name exactly the same inputs and order."""
    validate_manifest(manifest)
    frames = _source_frames(source_frame_ids)
    if len(images) != len(frames) or list(manifest.frame_ids) != frames:
        raise ValueError("runner and sequence manifest frame IDs differ")
    if tuple(images.shape[1:3]) != (manifest.input_height, manifest.input_width):
        raise ValueError("runner and sequence manifest image dimensions differ")
    expected_ids = [query.query_id for query in manifest.queries]
    if [str(value) for value in query_ids] != expected_ids:
        raise ValueError("runner and sequence manifest query IDs/order differ")
    expected_uv = np.asarray([query.pixel_xy for query in manifest.queries], dtype=np.float32)
    if not np.array_equal(np.asarray(query_uv, dtype=np.float32), expected_uv):
        raise ValueError("runner and sequence manifest query pixels/order differ")
    return frames


def _source_frames(source_frame_ids) -> list[int]:
    raw = np.asarray(source_frame_ids)
    if raw.ndim != 1 or raw.dtype.kind not in "iu" or not len(raw):
        raise ValueError("source frame IDs must be a nonempty integer vector")
    frames = raw.astype(np.int64).tolist()
    if frames != list(range(frames[0], frames[0] + len(frames))):
        raise ValueError("Part B v0.1 windows require consecutive source frame IDs (stride 1)")
    return frames


def aggregate_pass_costs(passes: Sequence[Any]) -> CostRecord:
    """Sum runtime/pass counts, take peak memory, and retain unmeasured status."""
    if not passes:
        raise ValueError("a result needs at least one actual tracker pass")
    costs = [chunk.costs for chunk in passes]
    runtime = [cost.get("runtime_s") for cost in costs]
    memory = [cost.get("peak_cuda_allocated_bytes") for cost in costs]
    if any(value is not None and (not np.isfinite(value) or value < 0)
           for value in runtime + memory):
        raise ValueError("pass runtime/memory must be finite and nonnegative")
    counted = [int(cost.get("n_passes", 1)) for cost in costs]
    if any(count < 1 for count in counted):
        raise ValueError("each executed chunk must count at least one pass")
    measured = (all(cost.get("measured") is True for cost in costs)
                and all(value is not None for value in runtime + memory))
    return CostRecord(
        runtime_s=sum(runtime) if all(value is not None for value in runtime) else None,
        flops=None,
        peak_memory_mb=max(memory) / 2**20 if all(value is not None for value in memory) else None,
        n_passes=sum(counted), measured=measured,
        notes=("Sum of executed chunk runtimes; peak allocated CUDA memory in MiB. "
               "FLOPs unmeasured. See pass ledger for reserved memory and encoder costs. "
               "Shared prefix and model loading are recorded separately for paired runs."),
    )


def snapshot_to_chunk_result(snapshot, manifest: SequenceManifest, source_frame_ids,
                             *, config_id: str, input_state_id: str,
                             pass_start: int = 0, roles: Sequence[str] | None = None) -> ChunkResult:
    """Export selected cumulative snapshot passes with an explicit index mapping.

    For a branch, select only its candidate and continuation passes. For a full
    policy run, select all passes with ``roles=['fixed', ...]``. A policy's
    latest-pass features should use that pass's raw outputs, not this stitched
    cumulative view.
    """
    validate_manifest(manifest)
    frames = _source_frames(source_frame_ids)
    if frames != list(manifest.frame_ids):
        raise ValueError("source mapping and sequence manifest frame IDs differ")
    if not isinstance(pass_start, int) or pass_start < 0 or pass_start >= len(snapshot.passes):
        raise ValueError("pass_start must select an existing executed pass")
    passes = snapshot.passes[pass_start:]
    roles = list(roles) if roles is not None else ["fixed"] * len(passes)
    if len(roles) != len(passes):
        raise ValueError("one window role is required per selected pass")
    if snapshot.end_frame >= len(frames):
        raise ValueError("snapshot extends beyond the source-frame mapping")
    start, end = passes[0].start, snapshot.end_frame
    windows = [ChunkWindow(frames[p.start], frames[p.end], p.length, role, p.terminal)
               for p, role in zip(passes, roles)]
    terminal = passes[0].terminal if "candidate" in roles else passes[-1].terminal
    result = ChunkResult(
        result_version="0.1", sequence_id=manifest.sequence_id,
        state_id=snapshot.state_id, config_id=config_id, length=passes[0].length,
        overlap=manifest.overlap, candidate_start=frames[start],
        candidate_end=frames[passes[0].end], terminal=terminal,
        frame_ids=frames[start:end + 1], query_ids=[query.query_id for query in manifest.queries],
        trajectories_global=np.array(snapshot.traj[start:end + 1], copy=True),
        confidence=np.array(snapshot.conf[start:end + 1], copy=True), windows=windows,
        costs=aggregate_pass_costs(passes), coordinate_frame=manifest.coordinate_frame,
        input_state_id=input_state_id,
        optional_signals={"model_frame_ids": list(range(start, end + 1)),
                          "source_frame_offset": frames[0]},
    )
    validate_chunk_result(result)
    return result


@dataclass
class PairCollection:
    paired: PairedRecord
    prefix: Any
    final_snapshots: dict[int, Any]
    prefix_costs: CostRecord
    branch_pass_start: int


def _snapshot_fingerprint(snapshot) -> str:
    digest = hashlib.sha256()
    digest.update(str(snapshot.state_id).encode())
    digest.update(str(snapshot.end_frame).encode())
    for array in (snapshot.traj, snapshot.conf):
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    # Real snapshots also carry appearance, overlap geometry and alignment.
    # Include all of them in the isolation check; legacy CPU doubles omit them.
    for name in ('session_id', 'start_frame', 'frame_count', 'overlap'):
        digest.update(str(getattr(snapshot, name, None)).encode())
    extra = []
    if hasattr(snapshot, 'appearance'):
        digest.update(snapshot.appearance.dtype.encode())
        extra.append(snapshot.appearance.values)
    if hasattr(snapshot, 'overlap_geometry'):
        extra.append(snapshot.overlap_geometry)
    if hasattr(snapshot, 'transform'):
        extra.extend(snapshot.transform)
    for array in extra:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def collect_pair(session, manifest: SequenceManifest, source_frame_ids, *, prefix_chunks: int = 1,
                 scoring_frame_ids: Sequence[int] | None = None,
                 branch_order: Sequence[int] = (48, 64), pair_id: str | None = None,
                 on_event=None, on_pass=None) -> PairCollection:
    """Run a shared fixed-48 prefix, fork, then continue both with fixed 48.

    The session must be constructed on the exact common endpoint prefix of the
    clip. The default scored interval starts immediately after the short
    candidate ends and ends at that shared endpoint. Explicit scoring IDs may
    narrow this interval, but must be shared and fully covered by both exports.
    """
    validate_manifest(manifest)
    frames = _source_frames(source_frame_ids)
    if len(frames) != session.frame_count or frames != list(manifest.frame_ids):
        raise ValueError("session, source mapping, and sequence manifest frame IDs differ")
    if session.query_count != len(manifest.queries):
        raise ValueError("session and sequence manifest query counts differ")
    if not isinstance(prefix_chunks, int) or isinstance(prefix_chunks, bool) or prefix_chunks < 1:
        raise ValueError("prefix_chunks must be positive")
    if tuple(sorted(branch_order)) != (48, 64):
        raise ValueError("branch_order must contain 48 and 64 exactly once")
    expected_prefix_end = 47 + 40 * (prefix_chunks - 1)
    candidate_start = expected_prefix_end - manifest.overlap + 1
    if candidate_start + 64 > len(frames):
        raise ValueError("common endpoint must contain full 48 and 64 candidates after the prefix")
    if scoring_frame_ids is None:
        scoring_frame_ids = frames[candidate_start + 48:]
    if any(isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer))
           for frame in scoring_frame_ids):
        raise ValueError("scoring frame IDs must be integers")
    scoring_frame_ids = [int(frame) for frame in scoring_frame_ids]
    if (not scoring_frame_ids or scoring_frame_ids != sorted(set(scoring_frame_ids))
            or scoring_frame_ids[-1] != frames[-1]
            or any(frame not in frames[candidate_start:] for frame in scoring_frame_ids)):
        raise ValueError("scoring frames must be ordered, common, covered, and include the endpoint")
    emit = on_event or (lambda event: None)
    indices = {"shared_prefix": 0, "branch_48": 0, "branch_64": 0}

    def advance(incoming, length, stage):
        index = indices[stage]
        event = {"stage": stage, "pass_index": index, "requested_length": length,
                 "input_state_id": incoming.state_id if incoming is not None else "initial"}
        emit({"event": "pass_started", **event})
        began = time.perf_counter()
        try:
            snapshot = session.initial(length) if incoming is None else session.advance(incoming, length)
        except Exception as error:
            failed = {"event": "pass_failed", **event,
                      "wall_seconds": time.perf_counter() - began,
                      "error_type": type(error).__name__, "error": str(error)}
            try:
                failed["memory_at_failure"] = dict(session.backend.memory())
            except Exception:
                pass
            emit(failed)
            raise
        chunk = snapshot.passes[-1]
        expected_start = 0 if incoming is None else incoming.end_frame - manifest.overlap + 1
        expected_end = min(expected_start + length, session.frame_count) - 1
        if (chunk.start, chunk.end, chunk.length) != (
                expected_start, expected_end, expected_end - expected_start + 1):
            raise RuntimeError("tracker returned a window inconsistent with the requested branch")
        expected_pass_count = 1 if incoming is None else len(incoming.passes) + 1
        if len(snapshot.passes) != expected_pass_count:
            raise RuntimeError("tracker did not retain exactly the executed incoming pass history")
        if incoming is not None and getattr(chunk, "input_state_id", incoming.state_id) != incoming.state_id:
            raise RuntimeError("tracker pass reports a different incoming snapshot")
        if on_pass is not None:
            on_pass(stage, index, chunk, snapshot)
        emit({"event": "pass_completed", **event, "output_state_id": snapshot.state_id,
              "start": frames[chunk.start], "end": frames[chunk.end],
              "costs": dict(chunk.costs)})
        indices[stage] += 1
        return snapshot

    prefix = advance(None, 48, "shared_prefix")
    for _ in range(prefix_chunks - 1):
        prefix = advance(prefix, 48, "shared_prefix")
    if prefix.end_frame != expected_prefix_end:
        raise RuntimeError("tracker prefix ended at an unexpected model frame")
    prefix_fingerprint = _snapshot_fingerprint(prefix)
    pass_start = len(prefix.passes)
    finals, branches = {}, {}
    for length in branch_order:
        stage = f"branch_{length}"
        snapshot = advance(prefix, length, stage)
        if _snapshot_fingerprint(prefix) != prefix_fingerprint:
            raise RuntimeError("candidate mutated the shared incoming snapshot")
        while snapshot.end_frame < session.frame_count - 1:
            previous_end = snapshot.end_frame
            snapshot = advance(snapshot, 48, stage)
            if snapshot.end_frame <= previous_end:
                raise RuntimeError("continuation did not make forward progress")
        if snapshot.end_frame != session.frame_count - 1:
            raise RuntimeError("branch did not stop at the shared endpoint")
        if _snapshot_fingerprint(prefix) != prefix_fingerprint:
            raise RuntimeError("continuation mutated the shared incoming snapshot")
        selected_passes = snapshot.passes[pass_start:]
        roles = ["candidate"] + ["continuation"] * (len(selected_passes) - 1)
        branches[length] = snapshot_to_chunk_result(
            snapshot, manifest, frames, config_id=f"paired_{length}_then_fixed48",
            input_state_id=prefix.state_id, pass_start=pass_start, roles=roles,
        )
        finals[length] = snapshot
    pair = PairedRecord(
        paired_version="0.1", pair_id=pair_id or f"{manifest.sequence_id}-{prefix.state_id[:16]}",
        sequence_id=manifest.sequence_id, incoming_state_id=prefix.state_id,
        scoring_frame_ids=scoring_frame_ids, query_ids=[query.query_id for query in manifest.queries],
        endpoint_frame=frames[-1], continuation_policy="fixed_48_overlap_8",
        branch_48=branches[48], branch_64=branches[64],
    )
    validate_paired_record(pair)
    return PairCollection(pair, prefix, finals, aggregate_pass_costs(prefix.passes), pass_start)


def write_pair_outputs(output: Path, collection: PairCollection, source_frame_ids) -> dict:
    """Write into a caller-created new output directory; retain raw chunk passes."""
    frames = _source_frames(source_frame_ids)
    if (output / "paired_record.json").exists():
        raise FileExistsError(output / "paired_record.json")
    ledger = {"shared_prefix": [], "branch_48": [], "branch_64": []}
    selections = [("shared_prefix", collection.prefix, 0)]
    selections += [(f"branch_{length}", collection.final_snapshots[length],
                    collection.branch_pass_start) for length in (48, 64)]
    for name, snapshot, start in selections:
        folder = output / name
        folder.mkdir(exist_ok=True)
        for index, chunk in enumerate(snapshot.passes[start:]):
            path = folder / f"pass_{index:03d}.npz"
            save_raw_pass(output, name, index, chunk, frames)
            ledger[name].append({"raw_output": str(path.relative_to(output)),
                                 "start": frames[chunk.start], "end": frames[chunk.end],
                                 "model_start": chunk.start, "model_end": chunk.end,
                                 "length": chunk.length, "terminal": chunk.terminal,
                                 "costs": dict(chunk.costs)})
    for length, branch in ((48, collection.paired.branch_48), (64, collection.paired.branch_64)):
        folder = output / f"branch_{length}"
        _write_json(folder / "chunk_result.json", branch.to_dict())
        np.savez_compressed(folder / "tracks.npz", traj=branch.trajectories_global,
                            conf=branch.confidence, frame_ids=np.asarray(branch.frame_ids),
                            query_ids=np.asarray(branch.query_ids))
    payload = collection.paired.to_dict()
    for length in (48, 64):
        payload[f"branch_{length}"] = {"path": f"branch_{length}/chunk_result.json"}
    _write_json(output / "paired_record.json", payload)
    _write_json(output / "pass_ledger.json", ledger)
    return ledger


def save_raw_pass(output: Path, stage: str, index: int, chunk, source_frame_ids) -> Path:
    """Journal a completed pass immediately, so later OOMs do not lose it."""
    if stage not in {"shared_prefix", "branch_48", "branch_64"} or index < 0:
        raise ValueError("invalid raw pass stage/index")
    frames = _source_frames(source_frame_ids)
    folder = output / stage
    folder.mkdir(exist_ok=True)
    path = folder / f"pass_{index:03d}.npz"
    values = dict(traj_global=chunk.traj_global, pred_local=chunk.pred_local,
                  confidence=chunk.confidence,
                  frame_ids=np.asarray(frames[chunk.start:chunk.end + 1], dtype=np.int64),
                  model_frame_ids=np.arange(chunk.start, chunk.end + 1, dtype=np.int64))
    if path.exists():
        # Final export can reuse the just-journaled file, but never replace it.
        with np.load(path, allow_pickle=False) as existing:
            if set(existing.files) != set(values) or any(
                    not np.array_equal(existing[key], value, equal_nan=True)
                    for key, value in values.items()):
                raise FileExistsError(f"existing raw output differs: {path}")
    else:
        np.savez_compressed(path, **values)
    return path


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
