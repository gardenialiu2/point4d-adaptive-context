#!/usr/bin/env python3
"""December 1 diagnostics on the official 13, first 1,000 frames.

Same clips, frames, queries, overlap, image size, seed, and scorer as
``scripts/run_test_batch.py``. These runs explain the test result. They do not
choose, refit, or replace a policy. See docs/experiment-log/DIAGNOSTICS_PLAN_2026-12-01.md.

One group per call, one GPU per process:

    check  fixed 48 on dancingroom1_3rd1; must reproduce the saved test error
    G1     median tree with decision logging
    G2     fixed 32, 80, 96
    G3     fixed 128 and fixed 48 (A100 80 GB; 128 can exceed an A6000)
    G4     random lengths, seeds 0, 1, 2
    G5     fixed 48 with one forced switch to 32 or 96 at decision 5, 10, 15, or 20

Examples:

    python scripts/run_diagnostics.py check
    python scripts/run_diagnostics.py G1
    python scripts/run_diagnostics.py G2 --only fixed_32 fixed_80

Every run writes metrics.json, decisions.json, and passes.json under
<output>/<group>/<clip>/<policy>/. A finished run is skipped on restart.
<output>/<group>/summary.json collects the rows. The check exits with status 3
if the error does not reproduce.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_test_batch as base  # noqa: E402

TREE_CONFIG = ROOT / "configs/validation-2026-11-30/median_tree/policy.json"
REFERENCE_SUMMARY = ROOT / "results/test-13-1000-2026-11-30/summary.json"
CHECK_CLIP = "dancingroom1_3rd1"
CHECK_TOLERANCE_M = 5e-4
SWITCH_CLIPS = (
    "dancingroom1_3rd",
    "dancingroom1_3rd1",
    "dancingroom1_3rd2",
    "seminar_g110_0315_ego1",
    "ani14_new_",
)
SWITCH_DECISIONS = (5, 10, 15, 20)
SWITCH_LENGTHS = (32, 96)
RANDOM_SEEDS = (0, 1, 2)


def plan(group: str) -> tuple[list[dict], tuple[str, ...]]:
    """Return (policies, clips). A policy is {name, policy, config}."""

    if group == "check":
        return [{"name": "fixed_48", "policy": "fixed_48", "config": None}], (CHECK_CLIP,)
    if group == "G1":
        return [{"name": "median_tree", "policy": "learned_direct", "config_path": str(TREE_CONFIG)}], base.SEQUENCES
    if group in ("G2", "G3"):
        lengths = (32, 80, 96) if group == "G2" else (128,)
        policies = [
            {"name": f"fixed_{length}", "policy": "diag_fixed", "config": {"length": length}}
            for length in lengths
        ]
        if group == "G3":
            # Same-hardware fixed 48 so the 128 runtime has a ratio on this GPU.
            policies.insert(0, {"name": "fixed_48", "policy": "fixed_48", "config": None})
        return policies, base.SEQUENCES
    if group == "G4":
        return [
            {"name": f"random_seed{seed}", "policy": "diag_random", "config": {"seed": seed, "first_length": 48}}
            for seed in RANDOM_SEEDS
        ], base.SEQUENCES
    if group == "G5":
        return [
            {
                "name": f"switch_{length}_at_{decision}",
                "policy": "diag_forced_switch",
                "config": {"base_length": 48, "switch_length": length, "switch_decision": decision},
            }
            for length in SWITCH_LENGTHS
            for decision in SWITCH_DECISIONS
        ], SWITCH_CLIPS
    raise SystemExit(f"unknown group {group}")


def reference_error(clip: str) -> float:
    rows = json.loads(REFERENCE_SUMMARY.read_text())["rows"]
    for row in rows:
        if row["sequence_id"] == clip and row["policy"] == "fixed_48":
            return float(row["error_epe_m"])
    raise SystemExit(f"no saved fixed 48 error for {clip} in {REFERENCE_SUMMARY}")


def accepted_lengths(passes: list[dict]) -> list[int]:
    return [int(item["requested_length"]) for item in passes if item.get("accepted")]


def describe(policy: dict, passes: list[dict], decisions: list[dict]) -> dict:
    lengths = accepted_lengths(passes)
    extra = {
        "accepted_lengths": lengths,
        "n_chunks_not_48": sum(length != 48 for length in lengths),
        "n_decisions": len(decisions),
    }
    config = policy.get("config") or {}
    if policy["policy"] == "diag_forced_switch":
        target = int(config["switch_decision"])
        extra["switch_applied"] = target < len(decisions) and int(decisions[target]["decision"]["action"]) == int(config["switch_length"])
    return extra


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=("check", "G1", "G2", "G3", "G4", "G5"))
    parser.add_argument("--data", type=Path, default=ROOT / "data/pointodyssey/test")
    parser.add_argument("--output", type=Path, default=ROOT / "results/diagnostics-2026-12-01")
    parser.add_argument("--only", nargs="+", help="run only these policy names from the group")
    parser.add_argument("--clips", nargs="+", help="run only these clips from the group")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and write configs; no GPU")
    args = parser.parse_args()

    policies, clips = plan(args.group)
    if args.only:
        unknown = set(args.only) - {item["name"] for item in policies}
        if unknown:
            raise SystemExit(f"not in {args.group}: {sorted(unknown)}")
        policies = [item for item in policies if item["name"] in args.only]
    if args.clips:
        unknown = set(args.clips) - set(clips)
        if unknown:
            raise SystemExit(f"not in {args.group}: {sorted(unknown)}")
        clips = tuple(clip for clip in clips if clip in args.clips)

    out = args.output / args.group
    prepared_root = args.output / "prepared"
    for item in policies:
        if item.get("config") is not None:
            path = out / "configs" / f"{item['name']}.json"
            base.write_json(path, item["config"])
            item["config_path"] = str(path)
        item.setdefault("config_path", None)
    print(json.dumps({"event": "plan", "group": args.group, "clips": list(clips),
                      "policies": [item["name"] for item in policies],
                      "runs": len(clips) * len(policies)}), flush=True)
    if args.dry_run:
        return 0

    import torch
    from adaptive_point4d.backbone import load_frozen
    from adaptive_point4d.contracts import SequenceManifest
    from adaptive_point4d.inputs import load_inputs
    from adaptive_point4d.paired_runner import validate_execution_inputs

    lock = json.loads((ROOT / "configs/upstream.json").read_text())
    started = time.perf_counter()
    model, hardware = load_frozen(ROOT / "third_party/Point4D", ROOT / "checkpoints/point4d_final.pt", lock)
    gpu = hardware.get("gpu")
    print(json.dumps({"event": "model_loaded", "seconds": round(time.perf_counter() - started, 1), "gpu": gpu}), flush=True)

    summary_policies = [(item["name"], item["policy"], item["config_path"]) for item in policies]
    rows: list[dict] = []
    skipped: list[dict] = []
    for clip in clips:
        prepared = prepared_root / clip
        try:
            base.prepare_clip(args.data / clip, prepared, clip)
            manifest = SequenceManifest.from_dict(json.loads((prepared / "sequence_manifest.json").read_text()))
            images, uv, query_ids, frame_ids, _info = load_inputs(prepared / "runner_manifest.json")
            validate_execution_inputs(images, uv, query_ids, frame_ids, manifest)
        except Exception as error:
            skipped.append({"sequence_id": clip, "error": f"{type(error).__name__}: {error}"})
            print(json.dumps({"event": "skip", "sequence": clip, "error": str(error)}), flush=True)
            traceback.print_exc()
            base.write_json(out / "summary.json", base.summarize(rows, skipped, gpu, summary_policies))
            continue
        for item in policies:
            folder = out / clip / item["name"]
            done = folder / "metrics.json"
            if done.is_file():
                rows.append(json.loads(done.read_text()))
                print(json.dumps({"event": "already_done", "sequence": clip, "policy": item["name"]}), flush=True)
                continue
            print(json.dumps({"event": "start", "sequence": clip, "policy": item["name"]}), flush=True)
            began = time.perf_counter()
            kept: dict = {}
            row = base.one_run(
                model, images, uv, query_ids, frame_ids, manifest, item["policy"], item["config_path"],
                prepared / "ground_truth.json", keep=kept,
            )
            row.update(
                sequence_id=clip,
                scene=base.scene_of(clip),
                policy=item["name"],
                runner_policy=item["policy"],
                config=item.get("config"),
                wall_seconds=time.perf_counter() - began,
                gpu=gpu,
                **describe(item, kept["passes"], kept["decisions"]),
            )
            base.write_json(folder / "decisions.json", kept["decisions"])
            base.write_json(folder / "passes.json", kept["passes"])
            base.write_json(done, row)
            rows.append(row)
            print(json.dumps({"event": "done", **{key: row[key] for key in ("sequence_id", "policy", "error_epe_m", "runtime_s")}}), flush=True)
            torch.cuda.empty_cache()
        base.write_json(out / "summary.json", base.summarize(rows, skipped, gpu, summary_policies))

    if args.group == "check":
        if not rows:
            print(json.dumps({"event": "check_failed", "reason": "no run finished", "skipped": skipped}), flush=True)
            return 3
        expected = reference_error(CHECK_CLIP)
        got = float(rows[0]["error_epe_m"])
        result = {"clip": CHECK_CLIP, "expected_m": expected, "got_m": got,
                  "difference_m": got - expected, "tolerance_m": CHECK_TOLERANCE_M, "gpu": gpu,
                  "passed": abs(got - expected) <= CHECK_TOLERANCE_M}
        base.write_json(out / "check.json", result)
        print(json.dumps({"event": "check", **result}), flush=True)
        return 0 if result["passed"] else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
