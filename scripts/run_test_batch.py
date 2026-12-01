#!/usr/bin/env python3
"""Run the median tree and fixed 48 on the official 13, first 1000 frames."""

from __future__ import annotations

import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEQUENCES = (
    "ani12_new_f",
    "ani14_new_",
    "ani2",
    "anima5_s",
    "cab_e_3rd",
    "dancingroom1_3rd",
    "dancingroom1_3rd1",
    "dancingroom1_3rd2",
    "dancingroom3_3rd",
    "egobody_egocentric",
    "seminar_g110_0315_3rd",
    "seminar_g110_0315_ego1",
    "seminar_g110_0315_ego2",
)
POLICIES = (
    ("median_tree", "learned_direct", ROOT / "configs/validation-2026-11-30/median_tree/policy.json"),
    ("fixed_48", "fixed_48", None),
    ("fixed_64", "fixed_64", None),
)
SCENES = {
    "dancingroom1_3rd": "dancingroom1",
    "dancingroom1_3rd1": "dancingroom1",
    "dancingroom1_3rd2": "dancingroom1",
    "dancingroom3_3rd": "dancingroom3",
    "seminar_g110_0315_3rd": "seminar_g110_0315",
    "seminar_g110_0315_ego1": "seminar_g110_0315",
    "seminar_g110_0315_ego2": "seminar_g110_0315",
}


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot write {type(value).__name__} to JSON")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_jsonable) + "\n")


def scene_of(sequence: str) -> str:
    return SCENES.get(sequence, sequence)


def prepare_clip(source: Path, destination: Path, sequence: str) -> None:
    if (destination / "runner_manifest.json").is_file():
        return
    from adaptive_point4d.pointodyssey import write_manifest_dir

    if destination.exists():
        raise RuntimeError(f"{destination} exists without a runner manifest")
    write_manifest_dir(
        source / "anno.npz",
        destination,
        sequence,
        scene_of(sequence),
        "test",
        max_frames=1000,
        max_points=32,
        source_coordinates="world",
        initial_rgb=source / "rgbs" / "rgb_00000.jpg",
        lengths=(32, 48, 64, 80, 96, 128),
    )
    manifest = json.loads((destination / "sequence_manifest.json").read_text())
    runner = {
        "schema_version": 1,
        "sequence_id": manifest["sequence_id"],
        "split": "test",
        "input": str((source / "rgbs").resolve()),
        "start_frame": 0,
        "frame_step": 1,
        "max_frames": 1000,
        "image_hw": [294, 518],
        "queries": {
            "type": "explicit",
            "uv": [query["pixel_xy"] for query in manifest["queries"]],
            "ids": [query["query_id"] for query in manifest["queries"]],
        },
    }
    write_json(destination / "runner_manifest.json", runner)


def memory_of(passes: list[dict]) -> tuple[float, float]:
    peaks = []
    weights = []
    for item in passes:
        costs = item.get("costs") or {}
        peak = costs.get("peak_cuda_allocated_bytes")
        runtime = costs.get("runtime_s")
        if peak is None or runtime is None:
            continue
        peaks.append(float(peak) / 2**30)
        weights.append(float(runtime))
    if not peaks:
        raise RuntimeError("a pass is missing memory or runtime")
    weight = sum(weights)
    mean = sum(peak * runtime for peak, runtime in zip(peaks, weights)) / weight
    return mean, max(peaks)


def one_run(model, images, uv, query_ids, frame_ids, manifest, policy_name, config_path, ground_truth, keep=None):
    """Run one policy and score it. If ``keep`` is a dict, the decision log and
    pass ledger are stored in it so the caller can save them."""
    import torch
    from adaptive_point4d.contracts import GroundTruth
    from adaptive_point4d.handoff import TrackerSession
    from adaptive_point4d.metrics import score_prediction
    from adaptive_point4d.runner import run_policy_session

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    session = TrackerSession(model, images, uv, overlap=manifest.overlap)
    outcome = run_policy_session(
        session,
        manifest,
        frame_ids,
        policy_name,
        seed=0,
        config_path=config_path,
    )
    truth = GroundTruth.from_dict(json.loads(ground_truth.read_text()))
    score = score_prediction(
        outcome.snapshot.traj,
        [int(frame) for frame in frame_ids],
        truth,
        truth.frame_ids,
        query_ids=[str(item) for item in query_ids],
    )
    if keep is not None:
        keep["decisions"] = outcome.decisions
        keep["passes"] = outcome.passes
    mean_memory, peak_memory = memory_of(outcome.passes)
    first = next(item["requested_length"] for item in outcome.passes)
    return {
        "error_epe_m": score.epe,
        "runtime_s": outcome.costs["runtime_s"] if isinstance(outcome.costs, dict) else outcome.costs.runtime_s,
        "mean_gpu_allocated_gib": mean_memory,
        "peak_gpu_allocated_gib": peak_memory,
        "n_passes": len(outcome.passes),
        "first_requested_length": int(first),
        "n_valid": score.n_valid,
    }


def summarize(rows: list[dict], skipped: list[dict], gpu: str | None, policies=POLICIES) -> dict:
    summary = {
        "gpu": gpu,
        "frames": 1000,
        "videos": list(SEQUENCES),
        "skipped": skipped,
        "policies": {},
        "scenes": {},
    }
    for name, _policy, _config in policies:
        chosen = [row for row in rows if row["policy"] == name and row.get("error_epe_m") is not None]
        if not chosen:
            continue
        summary["policies"][name] = {
            "mean_error_m": float(np.mean([row["error_epe_m"] for row in chosen])),
            "mean_runtime_s": float(np.mean([row["runtime_s"] for row in chosen])),
            "mean_gpu_allocated_gib": float(np.mean([row["mean_gpu_allocated_gib"] for row in chosen])),
            "peak_gpu_allocated_gib": float(max(row["peak_gpu_allocated_gib"] for row in chosen)),
            "n_videos": len(chosen),
        }
        by_scene: dict[str, list[float]] = {}
        for row in chosen:
            by_scene.setdefault(row["scene"], []).append(row["error_epe_m"])
        summary["scenes"][name] = {scene: float(np.mean(values)) for scene, values in sorted(by_scene.items())}
    summary["rows"] = rows
    return summary


def main() -> None:
    import torch
    from adaptive_point4d.backbone import load_frozen
    from adaptive_point4d.contracts import SequenceManifest
    from adaptive_point4d.inputs import load_inputs
    from adaptive_point4d.paired_runner import validate_execution_inputs

    data = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/pointodyssey/test")
    output = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "results/test-13-1000-2026-11-30")
    chosen = [item for item in POLICIES if item[0] == sys.argv[3]] if len(sys.argv) > 3 else POLICIES[:2]
    if len(sys.argv) > 3 and not chosen:
        raise SystemExit(f"unknown policy {sys.argv[3]}")
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT / "configs/upstream.json").read_text())
    started = time.perf_counter()
    model, hardware = load_frozen(ROOT / "third_party/Point4D", ROOT / "checkpoints/point4d_final.pt", lock)
    gpu = hardware.get("gpu")
    print(json.dumps({"event": "model_loaded", "seconds": round(time.perf_counter() - started, 1), "gpu": gpu}), flush=True)
    rows: list[dict] = []
    skipped: list[dict] = []
    for sequence in SEQUENCES:
        source = data / sequence
        prepared = output / "prepared" / sequence
        try:
            prepare_clip(source, prepared, sequence)
            manifest = SequenceManifest.from_dict(json.loads((prepared / "sequence_manifest.json").read_text()))
            images, uv, query_ids, frame_ids, _info = load_inputs(prepared / "runner_manifest.json")
            validate_execution_inputs(images, uv, query_ids, frame_ids, manifest)
        except Exception as error:
            skipped.append({"sequence_id": sequence, "error": f"{type(error).__name__}: {error}"})
            print(json.dumps({"event": "skip", "sequence": sequence, "error": str(error)}), flush=True)
            traceback.print_exc()
            write_json(output / "summary.json", summarize(rows, skipped, gpu, chosen))
            continue
        for name, policy_name, config in chosen:
            folder = output / sequence / name
            folder.mkdir(parents=True, exist_ok=True)
            print(json.dumps({"event": "start", "sequence": sequence, "policy": name}), flush=True)
            began = time.perf_counter()
            kept: dict = {}
            row = one_run(
                model, images, uv, query_ids, frame_ids, manifest, policy_name, config,
                prepared / "ground_truth.json", keep=kept,
            )
            write_json(folder / "decisions.json", kept["decisions"])
            write_json(folder / "passes.json", kept["passes"])
            row.update(
                sequence_id=sequence,
                scene=scene_of(sequence),
                policy=name,
                wall_seconds=time.perf_counter() - began,
                gpu=gpu,
            )
            write_json(folder / "metrics.json", row)
            rows.append(row)
            print(json.dumps({"event": "done", **{key: row[key] for key in ("sequence_id", "policy", "error_epe_m", "runtime_s")}}), flush=True)
            torch.cuda.empty_cache()
        write_json(output / "summary.json", summarize(rows, skipped, gpu, chosen))
    print(json.dumps(summarize(rows, skipped, gpu, chosen)["policies"], indent=2), flush=True)


if __name__ == "__main__":
    main()
