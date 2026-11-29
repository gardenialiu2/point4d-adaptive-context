"""Independent v0.2/v0.3 candidates with predicted prefix and common continuation.

All frame indices inside a session are model indices. Exports map them back to
consecutive original source IDs. Collection never opens annotation/label files.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np

from adaptive_point4d.contracts import (
    THREE_WAY_LENGTHS, THREE_WAY_VERSION, SIX_WAY_LENGTHS, SIX_WAY_VERSION, lengths_for_version, ChunkResult, ChunkWindow, CostRecord,
    TripleRecord, SequenceManifest, validate_chunk_result, validate_manifest, validate_triple_record,
)
from adaptive_point4d.paired_runner import _source_frames, _snapshot_fingerprint, aggregate_pass_costs
from adaptive_point4d.mixed_history import validate_prefix_lengths, prefix_end as history_end


def _prefix_fingerprint(snapshot):
    digest = hashlib.sha256(_snapshot_fingerprint(snapshot).encode())
    for p in snapshot.passes:
        digest.update(json.dumps([p.start, p.end, p.length, p.terminal, dict(p.costs)], sort_keys=True).encode())
        for array in (p.traj_global, p.pred_local, p.confidence):
            value = np.ascontiguousarray(array)
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass
class TripleCollection:
    triple: TripleRecord
    prefix: Any
    final_snapshots: dict[int, Any]
    prefix_costs: CostRecord
    branch_pass_start: int
    history: dict | None = None


def snapshot_to_three_way_result(snapshot, manifest, source_frame_ids, *, config_id,
                                 input_state_id, pass_start=0, roles=None):
    """Export a stateful snapshot explicitly as v0.2; never relabel v0.1 input."""
    validate_manifest(manifest)
    if manifest.manifest_version not in (THREE_WAY_VERSION, SIX_WAY_VERSION):
        raise ValueError("three-way exports require an explicit version 0.2 manifest")
    frames = _source_frames(source_frame_ids)
    if frames != manifest.frame_ids or not 0 <= pass_start < len(snapshot.passes):
        raise ValueError("invalid source mapping or selected pass history")
    passes = snapshot.passes[pass_start:]
    roles = list(roles) if roles is not None else ["fixed"] * len(passes)
    if len(roles) != len(passes) or snapshot.end_frame >= len(frames):
        raise ValueError("pass roles/source mapping do not cover the snapshot")
    start, end = passes[0].start, snapshot.end_frame
    result = ChunkResult(
        result_version=manifest.manifest_version, sequence_id=manifest.sequence_id,
        state_id=snapshot.state_id, config_id=config_id, length=passes[0].length,
        overlap=8, candidate_start=frames[start], candidate_end=frames[passes[0].end],
        terminal=passes[0].terminal if "candidate" in roles else passes[-1].terminal,
        frame_ids=frames[start:end + 1], query_ids=[query.query_id for query in manifest.queries],
        trajectories_global=np.array(snapshot.traj[start:end + 1], copy=True),
        confidence=np.array(snapshot.conf[start:end + 1], copy=True),
        windows=[ChunkWindow(frames[p.start], frames[p.end], p.length, role, p.terminal)
                 for p, role in zip(passes, roles)], costs=aggregate_pass_costs(passes),
        coordinate_frame=manifest.coordinate_frame, input_state_id=input_state_id,
        optional_signals={"model_frame_ids": list(range(start, end + 1)),
                          "source_frame_offset": frames[0], "action_menu": list(manifest.lengths)},
    )
    validate_chunk_result(result)
    return result


def collect_triple(session, manifest: SequenceManifest, source_frame_ids, *, prefix_chunks=1,
                   scoring_frame_ids=None, branch_order=None, triple_id=None,
                   on_event=None, on_pass=None, prefix_lengths=None, on_prefix=None,
                   score_all_new=False):
    """Fork candidates from an immutable predicted prefix, then fixed48.

    The session input ends exactly at the common endpoint. Full candidates must
    fit, and only continuation can be truncated. Default scoring begins just
    after the32 candidate for v0.2 or128 for v0.3. Explicit mixed histories use
    every unprocessed frame. Legacy fixed48 behavior is retained by default.
    """
    validate_manifest(manifest)
    if manifest.manifest_version not in (THREE_WAY_VERSION, SIX_WAY_VERSION):
        raise ValueError("collect_triple requires manifest_version 0.2 and lengths [32,48,64]")
    frames = _source_frames(source_frame_ids)
    if len(frames) != session.frame_count or frames != manifest.frame_ids:
        raise ValueError("session/source/manifest frame identities differ")
    if session.query_count != len(manifest.queries):
        raise ValueError("session and manifest query counts differ")
    if type(prefix_chunks) is not int or prefix_chunks < 1:
        raise ValueError("prefix_chunks must be positive")
    lengths = lengths_for_version(manifest.manifest_version)
    branch_order = lengths if branch_order is None else tuple(branch_order)
    if tuple(sorted(branch_order)) != lengths:
        raise ValueError("branch_order must contain 32,48,64 exactly once")
    explicit_history = prefix_lengths is not None
    if explicit_history and manifest.manifest_version != SIX_WAY_VERSION:
        raise ValueError("mixed histories require explicit v0.3")
    if explicit_history and prefix_chunks != 1:
        raise ValueError("prefix_lengths and prefix_chunks are mutually exclusive")
    prefix_lengths = validate_prefix_lengths(prefix_lengths if explicit_history else [48] * prefix_chunks)
    if explicit_history and len(prefix_lengths) < 3:
        raise ValueError("mixed-history states require at least three completed chunks")
    prefix_end = history_end(prefix_lengths)
    candidate_start = prefix_end - 7
    if candidate_start + max(lengths) > len(frames):
        raise ValueError("common endpoint must contain full 32,48,64 candidates")
    if explicit_history:
        score_all_new = True
    default_start = prefix_end + 1 if score_all_new else candidate_start + (32 if manifest.manifest_version == "0.2" else max(lengths))
    scoring_frame_ids = frames[default_start:] if scoring_frame_ids is None else list(scoring_frame_ids)
    if (not scoring_frame_ids or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in scoring_frame_ids)
            or scoring_frame_ids != sorted(set(scoring_frame_ids)) or scoring_frame_ids[-1] != frames[-1]
            or any(x not in frames[candidate_start:] for x in scoring_frame_ids)):
        raise ValueError("scoring frames must be shared, ordered, covered, and end at the common endpoint")
    if score_all_new and scoring_frame_ids != frames[prefix_end + 1:]:
        raise ValueError("all-new scoring must include every unprocessed frame and exclude overlap")
    emit = on_event or (lambda event: None)
    indices = {stage: 0 for stage in ["shared_prefix"] + [f"branch_{n}" for n in lengths]}

    def advance(incoming, length, stage):
        event = {"stage": stage, "pass_index": indices[stage], "requested_length": length,
                 "input_state_id": incoming.state_id if incoming is not None else "initial"}
        emit({"event": "pass_started", **event})
        began = time.perf_counter()
        try:
            snapshot = session.initial(length) if incoming is None else session.advance(incoming, length)
        except Exception as error:
            failed = {"event": "pass_failed", **event, "wall_seconds": time.perf_counter() - began,
                      "error_type": type(error).__name__, "error": str(error)}
            try:
                failed["memory_at_failure"] = dict(session.backend.memory())
            except Exception:
                pass
            emit(failed)
            raise
        chunk = snapshot.passes[-1]
        start = 0 if incoming is None else incoming.end_frame - 7
        end = min(start + length, session.frame_count) - 1
        if ((chunk.start, chunk.end, chunk.length) != (start, end, end - start + 1)
                or len(snapshot.passes) != (1 if incoming is None else len(incoming.passes) + 1)):
            raise RuntimeError("tracker pass differs from requested window/history")
        if incoming is not None and getattr(chunk, "input_state_id", incoming.state_id) != incoming.state_id:
            raise RuntimeError("tracker pass names a different incoming state")
        # Persist measured cost before raw-output serialization can fail.
        emit({"event": "pass_completed", **event, "output_state_id": snapshot.state_id,
              "start": frames[start], "end": frames[end], "costs": dict(chunk.costs)})
        if on_pass:
            on_pass(stage, indices[stage], chunk, snapshot)
        indices[stage] += 1
        return snapshot

    prefix = advance(None, 48, "shared_prefix")
    for length in prefix_lengths[1:]:
        prefix = advance(prefix, length, "shared_prefix")
    if prefix.end_frame != prefix_end:
        raise RuntimeError("predicted prefix ended at an unexpected model frame")
    fingerprint = _prefix_fingerprint(prefix)
    pass_start = len(prefix.passes)
    history = {"prefix_lengths": [p.length for p in prefix.passes],
               "accepted_history_newest_first": [
                   {"present": True, "length": p.length, "model_start": p.start, "model_end": p.end,
                    "source_start": frames[p.start], "source_end": frames[p.end],
                    "raw_prefix_pass_index": len(prefix.passes) - 1 - i}
                   for i, p in enumerate(reversed(prefix.passes[-3:]))],
               "state_fingerprint_before_branching": _snapshot_fingerprint(prefix),
               "state_and_raw_prefix_fingerprint": fingerprint,
               "feature_status": "unextracted; requires Vivian versioned extractor; no zero fill",
               "scoring_mode": "all_new" if score_all_new else "legacy_default_or_explicit"}
    while len(history["accepted_history_newest_first"]) < 3:
        history["accepted_history_newest_first"].append({"present": False, "length": None,
                                                      "raw_prefix_pass_index": None})
    emit({"event": "incoming_state_frozen", "input_state_id": prefix.state_id, **history})
    if on_prefix:
        on_prefix(prefix, history)
    if _prefix_fingerprint(prefix) != fingerprint:
        raise RuntimeError("prefix callback mutated the shared incoming snapshot")
    finals, branches = {}, {}
    for length in branch_order:
        snapshot = advance(prefix, length, f"branch_{length}")
        if _prefix_fingerprint(prefix) != fingerprint:
            raise RuntimeError("candidate mutated the shared incoming snapshot")
        while snapshot.end_frame < session.frame_count - 1:
            previous_end = snapshot.end_frame
            snapshot = advance(snapshot, 48, f"branch_{length}")
            if snapshot.end_frame <= previous_end:
                raise RuntimeError("continuation did not make forward progress")
        if snapshot.end_frame != session.frame_count - 1 or _prefix_fingerprint(prefix) != fingerprint:
            raise RuntimeError("continuation endpoint/state isolation failed")
        if any(np.shares_memory(x, y) for x in (snapshot.traj, snapshot.conf) for y in (prefix.traj, prefix.conf)):
            raise RuntimeError("branch arrays alias the shared incoming state")
        selected = snapshot.passes[pass_start:]
        branches[length] = snapshot_to_three_way_result(
            snapshot, manifest, frames, config_id=f"candidate_{length}_then_fixed48_v{manifest.manifest_version.replace('.', '')}",
            input_state_id=prefix.state_id, pass_start=pass_start,
            roles=["candidate"] + ["continuation"] * (len(selected) - 1))
        finals[length] = snapshot
    triple = TripleRecord(
        triple_version=manifest.manifest_version, triple_id=triple_id or f"{manifest.sequence_id}-{prefix.state_id[:16]}",
        sequence_id=manifest.sequence_id, incoming_state_id=prefix.state_id,
        scoring_frame_ids=[int(frame) for frame in scoring_frame_ids],
        query_ids=[query.query_id for query in manifest.queries], endpoint_frame=frames[-1],
        continuation_policy="fixed_48_overlap_8", branch_32=branches[32], branch_48=branches[48], branch_64=branches[64],
        **{f"branch_{n}": branches[n] for n in lengths if n > 64})
    validate_triple_record(triple)
    return TripleCollection(triple, prefix, finals, aggregate_pass_costs(prefix.passes), pass_start, history)


def save_triple_pass(output, stage, index, chunk, source_frame_ids):
    if stage not in {"shared_prefix", *(f"branch_{n}" for n in SIX_WAY_LENGTHS)} or type(index) is not int or index < 0:
        raise ValueError("invalid triple pass stage/index")
    frames = _source_frames(source_frame_ids)
    folder = Path(output) / stage
    folder.mkdir(exist_ok=True)
    path = folder / f"pass_{index:03d}.npz"
    arrays = {"traj_global": chunk.traj_global, "pred_local": chunk.pred_local,
              "confidence": chunk.confidence, "frame_ids": np.asarray(frames[chunk.start:chunk.end + 1]),
              "model_frame_ids": np.arange(chunk.start, chunk.end + 1)}
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            if set(existing.files) != set(arrays) or any(not np.array_equal(existing[key], value, equal_nan=True) for key, value in arrays.items()):
                raise FileExistsError(path)
    else:
        np.savez_compressed(path, **arrays)
    return path


def write_triple_outputs(output, collection, source_frame_ids):
    output = Path(output)
    if (output / "triple_record.json").exists():
        raise FileExistsError(output / "triple_record.json")
    frames = _source_frames(source_frame_ids)
    ledger = {}
    selections = [("shared_prefix", collection.prefix, 0)] + [
        (f"branch_{length}", collection.final_snapshots[length], collection.branch_pass_start)
        for length in collection.triple.branches]
    for stage, snapshot, first in selections:
        ledger[stage] = []
        for index, chunk in enumerate(snapshot.passes[first:]):
            path = save_triple_pass(output, stage, index, chunk, frames)
            ledger[stage].append({"raw_output": str(path.relative_to(output)),
                "start": frames[chunk.start], "end": frames[chunk.end], "model_start": chunk.start,
                "model_end": chunk.end, "length": chunk.length, "terminal": chunk.terminal,
                "input_state_id": getattr(chunk, "input_state_id", None), "costs": dict(chunk.costs)})
    payload = collection.triple.to_dict()
    for length, branch in collection.triple.branches.items():
        folder = output / f"branch_{length}"
        _write_json(folder / "chunk_result.json", branch.to_dict())
        np.savez_compressed(folder / "tracks.npz", traj=branch.trajectories_global,
                            conf=branch.confidence, frame_ids=np.asarray(branch.frame_ids), query_ids=np.asarray(branch.query_ids))
        payload[f"branch_{length}"] = {"path": f"branch_{length}/chunk_result.json"}
    _write_json(output / "pass_ledger.json", ledger)
    if collection.history is not None:
        _write_json(output / "history.json", collection.history)
    _write_json(output / "triple_record.json", payload)
    return ledger


def _write_json(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def save_incoming_state(output, snapshot):
    """Persist complete predicted handoff state before any candidate is attempted.

    Raw prefix passes are retained separately. No ground truth or pickle.
    """
    import hashlib
    output = Path(output)
    path = output / 'incoming_state.npz'
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, traj=snapshot.traj, conf=snapshot.conf,
                        appearance=snapshot.appearance.values,
                        overlap_geometry=snapshot.overlap_geometry,
                        transform_scale=np.asarray(snapshot.transform[0]),
                        transform_rotation=snapshot.transform[1],
                        transform_translation=snapshot.transform[2])
    _write_json(output / 'incoming_state.json', {
        'state_id': snapshot.state_id, 'session_id': snapshot.session_id,
        'start_frame': snapshot.start_frame, 'end_frame': snapshot.end_frame,
        'frame_count': snapshot.frame_count, 'overlap': snapshot.overlap,
        'appearance_dtype': snapshot.appearance.dtype,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'prefix_passes': len(snapshot.passes), 'ground_truth_initialized': False})
