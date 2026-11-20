"""Convert measured fixed-run artifacts to Part B's shared result contract."""

import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    ChunkResult, ChunkWindow, CostRecord, SequenceManifest, validate_chunk_result,
)


def export_fixed_result(run_directory, sequence_manifest, output):
    directory, output = Path(run_directory), Path(output)
    manifest = SequenceManifest.from_dict(json.loads(Path(sequence_manifest).read_text()))
    run = json.loads((directory / "run.json").read_text())
    if run.get("status") != "completed" or run.get("dry_run"):
        raise ValueError("Only completed GPU runs can be exported")
    if run["chunk_size"] not in manifest.lengths:
        raise ValueError("Run length is outside the manifest's declared action menu")
    if manifest.sampling_stride != 1:
        raise ValueError("Part B v0.1 windows require contiguous source frames")
    if run["input"]["spec"]["sequence_id"] != manifest.sequence_id:
        raise ValueError("Run and sequence manifest name different sequences")
    with np.load(directory / "tracks.npz", allow_pickle=False) as arrays:
        frames = arrays["frame_ids"].tolist()
        ids = [str(x) for x in arrays["query_ids"].tolist()]
        if not np.array_equal(arrays["model_frame_ids"], np.arange(len(frames))):
            raise ValueError("Model frame IDs must be contiguous from zero")
        if frames != manifest.frame_ids or ids != [q.query_id for q in manifest.queries]:
            raise ValueError("Frame/query IDs or their ordering differ from the manifest")
        if frames != list(range(frames[0], frames[-1] + 1)):
            raise ValueError("Source frame IDs must be contiguous")
        uv = np.asarray([q.pixel_xy for q in manifest.queries])
        if not np.allclose(arrays["query_uv"], uv, rtol=0, atol=1e-4):
            raise ValueError("Query initialization differs from the sequence manifest")
        windows = [ChunkWindow(
            frames[c["start"]], frames[c["end"]], c["length"], "fixed",
            c["length"] < run["chunk_size"],
        ) for c in run["costs"]["encoder_calls"]]
        identity = hashlib.sha256((
            run["input"]["processed_images_sha256"] + run["input"]["query_uv_sha256"]
            + run["input"]["query_ids_sha256"]
        ).encode()).hexdigest()
        result = ChunkResult(
            result_version=manifest.manifest_version, sequence_id=manifest.sequence_id,
            state_id=f"fixed-{run['chunk_size']}-{identity[:16]}",
            config_id=f"fixed_{run['chunk_size']}", length=windows[0].length,
            overlap=run["overlap"], candidate_start=windows[0].start,
            candidate_end=windows[0].end, terminal=windows[-1].terminal,
            frame_ids=frames, query_ids=ids, trajectories_global=arrays["traj"].copy(),
            confidence=arrays["conf"].copy(), windows=windows,
            costs=CostRecord(
                runtime_s=run["costs"]["tracking_seconds"], flops=None,
                peak_memory_mb=run["costs"]["peak_cuda_allocated_bytes"] / 2**20,
                n_passes=len(windows), measured=True,
                notes="Peak memory in MiB. Tracking includes encoder synchronization; model loading and warmup excluded and separately recorded in run.json. FLOPs unmeasured.",
            ), coordinate_frame=manifest.coordinate_frame,
            input_state_id=f"initial-inputs-{identity}",
            optional_signals={"provenance": {
                "runner_commit": run["runner_commit"], "hardware": run["hardware"],
                "anchor_source_frame": frames[0], "warmup_runs": run["warmup_runs"],
                "warmup_costs": run.get("warmup_costs"),
                "peak_reserved_bytes": run["costs"]["peak_cuda_reserved_bytes"],
                "input_identity": identity,
            }},
        )
    validate_chunk_result(result)
    result.costs.require_measured()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result.to_dict(), stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result
