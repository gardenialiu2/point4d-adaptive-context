"""Run pinned, frozen Point4D with one fixed schedule and export a Part B fixture."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_point4d.backbone import load_frozen, run_fixed
from adaptive_point4d.inputs import fixed_windows, load_inputs


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/baseline-corridor.json")
    parser.add_argument("--output", type=Path, required=True, help="Must not already exist")
    parser.add_argument("--upstream-root", type=Path, default=ROOT / "third_party/Point4D")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/point4d_final.pt")
    parser.add_argument("--chunk-size", type=int, choices=[32, 48, 64], default=48)
    parser.add_argument("--overlap", type=int, choices=[8], default=8)
    parser.add_argument("--warmup-runs", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Validate real inputs; no model loaded")
    args = parser.parse_args()
    # Refuse to mix outputs or silently replace an earlier run.
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output / "run.json"
    record = {"schema_version": 1, "status": "started",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.platform(),
              "seed": args.seed, "chunk_size": args.chunk_size, "overlap": args.overlap,
              "warmup_runs": args.warmup_runs, "dry_run": args.dry_run,
              "upstream_lock": json.loads((ROOT / "configs/upstream.json").read_text())}
    try:
        record["runner_commit"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        record["runner_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        write_json(manifest_path, record)
        preparation_start = time.perf_counter()
        images, uv, query_ids, frame_ids, input_info = load_inputs(args.manifest)
        record.update(input=input_info, frame_count=len(images), query_count=len(uv),
                      input_preparation_seconds=time.perf_counter() - preparation_start,
                      planned_windows=fixed_windows(len(images), args.chunk_size, args.overlap),
                      coordinate_system="first selected frame camera coordinates; predicted scale",
                      evaluation_status="unscored; reference annotations and protocol required")
        if args.dry_run:
            record["status"] = "inputs_validated_no_inference"
            write_json(manifest_path, record)
            print(json.dumps({"status": record["status"], "frames": len(images),
                              "queries": len(uv), "run": str(manifest_path)}, indent=2))
            return
        import torch
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        loading_start = time.perf_counter()
        model, hardware = load_frozen(args.upstream_root, args.checkpoint, record["upstream_lock"])
        record.update(hardware=hardware, model_loading_seconds=time.perf_counter() - loading_start)
        write_json(manifest_path, record)
        if args.warmup_runs:
            _, _, warmup = run_fixed(model, images, uv, args.chunk_size, args.overlap)
            record["warmup_costs"] = warmup
            write_json(manifest_path, record)
        trajectories, confidence, costs = run_fixed(model, images, uv, args.chunk_size, args.overlap)
        if trajectories.shape != (len(images), len(uv), 3) or confidence.shape != (len(images), len(uv)):
            raise RuntimeError("Unexpected upstream output shapes")
        observed = [{key: call[key] for key in ["start", "end", "length"]}
                    for call in costs["encoder_calls"]]
        if observed != record["planned_windows"]:
            raise RuntimeError("Actual upstream windows differ from planned windows")
        # Retain all predictions, including failures; do not silently filter hard points.
        record["nonfinite_trajectory_values"] = int((~np.isfinite(trajectories)).sum())
        record["nonfinite_confidence_values"] = int((~np.isfinite(confidence)).sum())
        save_start = time.perf_counter()
        np.savez_compressed(args.output / "tracks.npz", traj=trajectories, conf=confidence,
                            query_uv=uv, query_ids=query_ids, frame_ids=frame_ids,
                            model_frame_ids=np.arange(len(images), dtype=np.int64))
        record.update(status="completed", costs=costs, outputs={"tracks": "tracks.npz"},
                      serialization_seconds=time.perf_counter() - save_start,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        record["end_to_end_seconds_excluding_model_and_warmup"] = (
            record["input_preparation_seconds"] + costs["tracking_seconds"]
            + record["serialization_seconds"])
        write_json(manifest_path, record)
        print(json.dumps({"status": "completed", "run": str(manifest_path),
                          "tracking_seconds": costs["tracking_seconds"]}, indent=2))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        write_json(manifest_path, record)
        raise


if __name__ == "__main__":
    main()
