#!/usr/bin/env python3
"""Verify stateful Point4D against upstream and test real branch-order invariance.

This is a correctness harness, not an accuracy benchmark. It loads the frozen
model once, resets the same seed before each trial, and never changes tolerances
after seeing predictions. CPU tests inject analytic runners into run_checks;
only the CLI's CUDA load_frozen path produces a real-GPU verification record.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.backbone import file_sha256, load_frozen, run_fixed  # noqa: E402
from adaptive_point4d.handoff import TrackerSession  # noqa: E402
from adaptive_point4d.inputs import array_sha256, fixed_windows, load_inputs  # noqa: E402

DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 1e-3
DEFAULT_LENGTHS = (48, 64)  # The new 32-frame action requires explicit opt-in.
MIN_FRAMES = 104  # Initial 0..47, then a full 64-frame candidate at 40..103.
TOLERANCE_NOTES = (
    "Elementwise |candidate-reference| <= atol + rtol*|reference|, separately "
    "for trajectory coordinates and confidence. Default rtol is 0.1%, below "
    "the approximately 0.78% spacing of bf16 values near one; atol is in model "
    "coordinate units (or confidence-score units). This is a predeclared strict "
    "engineering equivalence gate, not an empirically calibrated bf16 noise "
    "bound or an accuracy threshold. Failure never automatically relaxes it."
)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def compare_arrays(reference, candidate, *, atol: float, rtol: float) -> dict:
    """Expose errors and explicit elementwise violations, never drop failures."""
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    report = {"reference_shape": list(reference.shape),
              "candidate_shape": list(candidate.shape), "atol": atol, "rtol": rtol}
    if reference.shape != candidate.shape:
        return {**report, "passed": False, "failure": "shape_mismatch"}
    a, b = reference.astype(np.float64), candidate.astype(np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    error = np.abs(b[finite] - a[finite])
    allowed = atol + rtol * np.abs(a[finite])
    relative = error[np.abs(a[finite]) > 0] / np.abs(a[finite][np.abs(a[finite]) > 0])
    violations = int((error > allowed).sum())
    nonfinite = int((~finite).sum())
    return {
        **report, "passed": nonfinite == 0 and violations == 0,
        "all_reference_finite": bool(np.isfinite(a).all()),
        "all_candidate_finite": bool(np.isfinite(b).all()),
        "nonfinite_pairs": nonfinite, "tolerance_violations": violations,
        "max_abs_error": float(error.max()) if error.size else None,
        "rmse": float(np.sqrt(np.mean(error ** 2))) if error.size else None,
        "max_relative_error_nonzero_reference": float(relative.max()) if relative.size else None,
        "finite_pairs": int(finite.sum()), "total_values": int(a.size),
    }


def snapshot_fingerprint(snapshot) -> str:
    """Hash semantic predicted state, excluding mutable costs and timing stats.

    A branch output is compared numerically, not by this exact hash. This hash
    only verifies that evaluating candidates did not mutate their shared input.
    """
    digest = hashlib.sha256()

    def array(name, value):
        a = np.ascontiguousarray(value)
        digest.update(name.encode())
        digest.update(str(a.dtype).encode())
        digest.update(json.dumps(list(a.shape)).encode())
        digest.update(a.tobytes())

    metadata = {name: getattr(snapshot, name) for name in
                ("start_frame", "end_frame", "frame_count", "overlap")}
    metadata["appearance_dtype"] = snapshot.appearance.dtype
    metadata["passes"] = [
        {name: getattr(p, name) for name in
         ("start", "end", "length", "requested_length", "terminal", "input_state_id")}
        for p in snapshot.passes
    ]
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    for name in ("traj", "conf", "overlap_geometry"):
        array(name, getattr(snapshot, name))
    array("appearance", snapshot.appearance.values)
    for index, value in enumerate(snapshot.transform):
        array(f"transform_{index}", value)
    for index, chunk in enumerate(snapshot.passes):
        for name in ("pred_local", "traj_global", "confidence"):
            array(f"pass_{index}_{name}", getattr(chunk, name))
    return digest.hexdigest()


def windows(snapshot) -> list[dict]:
    return [{"start": p.start, "end": p.end, "length": p.length} for p in snapshot.passes]


def snapshot_arrays(snapshot) -> dict:
    return {
        "traj": snapshot.traj, "conf": snapshot.conf,
        "last_pred_local": snapshot.passes[-1].pred_local,
        "last_traj_global": snapshot.passes[-1].traj_global,
        "appearance_values": snapshot.appearance.values,
        "transform_scale": np.asarray(snapshot.transform[0]),
        "transform_rotation": snapshot.transform[1],
        "transform_translation": snapshot.transform[2],
        "overlap_geometry": snapshot.overlap_geometry,
    }


def validated_lengths(lengths) -> tuple[int, ...]:
    """Keep the declared menu/order; reject duplicate or unsupported trials."""
    values = tuple(lengths)
    if (not values or any(isinstance(value, bool)
                          or not isinstance(value, (int, np.integer))
                          or value not in (32, 48, 64, 80, 96, 128) for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("lengths must be a nonempty, duplicate-free menu drawn from 32, 48, 64")
    return tuple(int(value) for value in values)


def minimum_frames(lengths) -> int:
    # Preserve the common predicted 48 prefix for all menus, including 32.
    return 40 + max(validated_lengths(lengths))


def run_checks(model, images, query_uv, *, reset_seed: Callable[[], None],
               atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL, lengths=DEFAULT_LENGTHS, fixed_runner=run_fixed,
               session_factory=TrackerSession, report=None,
               persist: Callable[[], None] | None = None,
               save_arrays: Callable[[str, dict], None] | None = None) -> dict:
    """Run all gates sequentially; injectable analytic runners are for CPU tests.

    The caller owns a report written before starting CUDA work. Every stage is
    recorded before execution, allowing CLI failures/OOMs to retain partial work.
    A failed gate stops further GPU work and raises without changing tolerance.
    """
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("Tolerances must be finite and nonnegative")
    lengths = validated_lengths(lengths)
    required = minimum_frames(lengths)
    if len(images) < required:
        raise ValueError(f"Need at least {required} frames for full {list(lengths)} candidates after the 48-frame prefix")
    report = {} if report is None else report
    report.update(tolerances={"atol": atol, "rtol": rtol, "notes": TOLERANCE_NOTES},
                  comparison_kind="same-input engineering correctness; no ground truth",
                  lengths=list(lengths), prefix_length=48,
                  checks=[])
    persist = persist or (lambda: None)
    save_arrays = save_arrays or (lambda name, values: None)

    def stage(name):
        check = {"name": name, "status": "started"}
        report["checks"].append(check)
        persist()
        return check

    def require(check, condition, reason):
        if not condition:
            check.update(status="failed", failure=reason)
            persist()
            raise RuntimeError(f"{check['name']}: {reason}")

    for length in lengths:
        check = stage(f"upstream_vs_stateful_fixed_{length}")
        expected = fixed_windows(len(images), length, 8)
        check["expected_windows"] = expected
        reset_seed()
        reference_traj, reference_conf, reference_costs = fixed_runner(
            model, images, query_uv, length, 8)
        save_arrays(f"fixed_reference_{length}", {"traj": reference_traj, "conf": reference_conf})
        observed = [{key: call[key] for key in ("start", "end", "length")}
                    for call in reference_costs["encoder_calls"]]
        check.update(reference_windows=observed, reference_costs=reference_costs)
        require(check, observed == expected, "upstream encoded windows differ from the fixed schedule")
        reset_seed()
        session = session_factory(model, images, query_uv, overlap=8)
        snapshot = session.initial(length)
        while not snapshot.is_complete:
            snapshot = session.advance(snapshot, length)
        save_arrays(f"fixed_stateful_{length}", snapshot_arrays(snapshot))
        check.update(stateful_windows=windows(snapshot),
                     stateful_costs=[dict(p.costs) for p in snapshot.passes],
                     stateful_state_id=snapshot.state_id,
                     trajectory=compare_arrays(reference_traj, snapshot.traj, atol=atol, rtol=rtol),
                     confidence=compare_arrays(reference_conf, snapshot.conf, atol=atol, rtol=rtol))
        require(check, windows(snapshot) == expected, "stateful windows differ from upstream")
        require(check, check["trajectory"]["passed"] and check["confidence"]["passed"],
                "nonfinite output or predeclared numerical tolerance exceeded")
        check["status"] = "passed"
        persist()
        # Snapshots hold CPU values only. Release the session before the next
        # fixed schedule; the shared frozen model remains loaded exactly once.
        del session, snapshot, reference_traj, reference_conf

    check = stage("branch_order_from_same_predicted_snapshot")
    reset_seed()
    session = session_factory(model, images, query_uv, overlap=8)
    incoming = session.initial(48)
    before = snapshot_fingerprint(incoming)
    save_arrays("branch_incoming", snapshot_arrays(incoming))
    check.update(incoming_state_id=incoming.state_id, incoming_fingerprint=before,
                 candidate_orders=[list(lengths), list(reversed(lengths))],
                 branch_order_exercises_distinct_lengths=len(lengths) > 1, attempts=[])
    persist()
    candidates = {}
    for order_index, order in enumerate((lengths, tuple(reversed(lengths)))):
        for length in order:
            attempt = {"order": order_index, "length": length, "status": "started"}
            check["attempts"].append(attempt)
            persist()
            reset_seed()
            candidate = session.advance(incoming, length)
            name = f"branch_order_{order_index}_length_{length}"
            save_arrays(name, snapshot_arrays(candidate))
            after = snapshot_fingerprint(incoming)
            attempt.update(incoming_unchanged=after == before, state_id=candidate.state_id,
                           windows=windows(candidate), costs=dict(candidate.passes[-1].costs))
            require(check, after == before, "candidate evaluation mutated the shared input snapshot")
            expected = [{"start": 0, "end": 47, "length": 48},
                        {"start": 40, "end": 40 + length - 1, "length": length}]
            require(check, windows(candidate) == expected, "branch did not evaluate the requested full candidate")
            require(check, np.array_equal(candidate.appearance.values, incoming.appearance.values),
                    "candidate changed the original appearance descriptor")
            attempt["status"] = "completed"
            candidates[order_index, length] = candidate
            persist()
    check["comparisons"] = {}
    for length in lengths:
        a, b = candidates[0, length], candidates[1, length]
        fields = {"trajectory": (a.traj, b.traj), "confidence": (a.conf, b.conf),
                  "raw_local_trajectory": (a.passes[-1].pred_local, b.passes[-1].pred_local),
                  "raw_global_trajectory": (a.passes[-1].traj_global, b.passes[-1].traj_global),
                  "transform_scale": (a.transform[0], b.transform[0]),
                  "transform_rotation": (a.transform[1], b.transform[1]),
                  "transform_translation": (a.transform[2], b.transform[2])}
        metrics = {name: compare_arrays(x, y, atol=atol, rtol=rtol)
                   for name, (x, y) in fields.items()}
        check["comparisons"][str(length)] = metrics
        # No state-id or timing equality: bf16-scale output jitter may alter a
        # content-derived state ID without violating the declared numeric gate.
        require(check, all(item["passed"] for item in metrics.values()),
                f"{length}-frame branch depends on evaluation order beyond tolerance")
    check.update(status="passed", incoming_unchanged=snapshot_fingerprint(incoming) == before)
    persist()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Part A schema_version=1 input manifest")
    parser.add_argument("--output", type=Path, required=True, help="New directory; never overwritten")
    parser.add_argument("--upstream-root", type=Path, default=ROOT / "third_party/Point4D")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/point4d_final.pt")
    parser.add_argument("--max-frames", type=int, default=120, help="Cap selected clip; 0 uses all manifest frames")
    parser.add_argument("--max-queries", type=int, help="Optional first-N query cap, fixed before inference")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lengths", type=int, nargs="+", choices=[32, 48, 64, 80, 96, 128],
                        default=list(DEFAULT_LENGTHS),
                        help="Predeclared fixed/branch menu; default 48 64 preserves legacy checks")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    run_path = args.output / "run.json"
    began = time.perf_counter()
    report = {"schema_version": 1, "status": "started", "execution_kind": "real_cuda_correctness",
              "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "seed": args.seed, "max_frames": args.max_frames, "max_queries": args.max_queries,
              "lengths": args.lengths, "prefix_length": 48,
              "tolerances": {"atol": args.atol, "rtol": args.rtol, "notes": TOLERANCE_NOTES},
              "model_load_count": 0, "artifacts": {}, "checks": []}

    def persist():
        write_json(run_path, report)

    persist()
    try:
        if (args.max_frames < 0 or (args.max_queries is not None and args.max_queries < 1)
                or not np.isfinite([args.atol, args.rtol]).all() or min(args.atol, args.rtol) < 0):
            raise ValueError("Invalid input limits or tolerances")
        lengths = validated_lengths(args.lengths)
        required = minimum_frames(lengths)
        report["runner_commit"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        report["runner_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        sources = [Path(__file__), ROOT / "src/adaptive_point4d/handoff.py",
                   ROOT / "src/adaptive_point4d/backbone.py", ROOT / "src/adaptive_point4d/inputs.py"]
        report["source_sha256"] = {str(p.relative_to(ROOT)): file_sha256(p) for p in sources}
        images, uv, query_ids, frame_ids, input_info = load_inputs(args.manifest)
        report["manifest_input"] = input_info
        report["unrestricted_frame_count"] = len(images)
        report["unrestricted_query_count"] = len(uv)
        if args.max_frames:
            images, frame_ids = images[:args.max_frames], frame_ids[:args.max_frames]
        if args.max_queries is not None:
            uv, query_ids = uv[:args.max_queries], query_ids[:args.max_queries]
        if len(images) < required:
            raise ValueError(f"Need at least {required} selected frames for full {list(lengths)} candidates after the 48-frame prefix")
        report.update(frame_count=len(images), query_count=len(uv), source_frame_ids=frame_ids.tolist(),
                      processed_images_sha256=array_sha256(images), query_uv_sha256=array_sha256(uv),
                      query_ids_sha256=array_sha256(query_ids),
                      coordinate_system="first selected frame camera coordinates; predicted scale")
        lock = json.loads((ROOT / "configs/upstream.json").read_text())
        report["upstream_lock"] = lock
        persist()
        import torch

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        def reset_seed():
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

        report["seed_controls"] = {"python_numpy_torch_cuda_reset_each_trial": True,
                                   "cudnn_benchmark": False, "cudnn_deterministic": True,
                                   "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                   "bitwise_gpu_determinism_assumed": False}
        reset_seed()
        load_start = time.perf_counter()
        model, hardware = load_frozen(args.upstream_root, args.checkpoint, lock)
        report.update(model_load_count=1, hardware=hardware,
                      model_loading_seconds=time.perf_counter() - load_start)
        persist()

        def save_arrays(name, arrays):
            path = args.output / f"{name}.npz"
            count = len(arrays["traj"])
            np.savez_compressed(path, **arrays, query_uv=uv, query_ids=query_ids,
                                source_frame_ids=frame_ids[:count], model_frame_ids=np.arange(count))
            report["artifacts"][name] = {"file": path.name, "bytes": path.stat().st_size,
                                         "sha256": file_sha256(path)}
            persist()

        run_checks(model, images, uv, reset_seed=reset_seed, atol=args.atol, rtol=args.rtol,
                   lengths=lengths,
                   report=report, persist=persist, save_arrays=save_arrays)
        report.update(status="passed", elapsed_seconds_including_loading=time.perf_counter() - began,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        persist()
        print(json.dumps({"status": "passed", "checks": [c["name"] for c in report["checks"]],
                          "run": str(run_path), "tolerances": report["tolerances"]}, indent=2))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error),
                      elapsed_seconds_including_loading=time.perf_counter() - began,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        if report["checks"] and report["checks"][-1]["status"] == "started":
            report["checks"][-1]["status"] = "failed"
        persist()
        raise


if __name__ == "__main__":
    main()
