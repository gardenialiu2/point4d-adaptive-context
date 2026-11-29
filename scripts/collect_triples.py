#!/usr/bin/env python3
"""Collect v0.2/v0.3 independent branches, including frozen mixed prefixes; no ground truth."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import SequenceManifest  # noqa: E402
from adaptive_point4d.inputs import array_sha256, load_inputs  # noqa: E402
from adaptive_point4d.paired_runner import validate_execution_inputs  # noqa: E402
from adaptive_point4d.mixed_history import prefix_end as history_end, validate_prefix_lengths  # noqa: E402
from adaptive_point4d.redesign_lifecycle import launch_blockers  # noqa: E402
from adaptive_point4d.triple_runner import (  # noqa: E402
    collect_triple, save_triple_pass, write_triple_outputs, save_incoming_state,
)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Part A input manifest (schema_version=1)")
    parser.add_argument("--sequence-manifest", type=Path, required=True,
                        help="Part B manifest with the same frame/query IDs and resized pixels")
    parser.add_argument("--output", type=Path, required=True, help="Must not already exist")
    parser.add_argument("--upstream-root", type=Path, default=ROOT / "third_party/Point4D")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/point4d_final.pt")
    parser.add_argument("--prefix-chunks", type=int, default=1,
                        help="Number of actual fixed-48 prefix chunks before forking")
    parser.add_argument("--prefix-plan", type=Path,
                        help="Frozen per-boundary job JSON containing prefix_lengths; explicit v0.3, all-new scoring")
    parser.add_argument("--launch-receipt", type=Path,
                        help="Verified redesign prerequisite/cap/deadline receipt; required for real mixed-history inference")
    parser.add_argument("--endpoint-frame", type=int,
                        help="Common inclusive SOURCE frame ID; defaults to clip end")
    parser.add_argument("--scoring-start-frame", type=int,
                        help="First common SOURCE scoring frame; defaults to just after the 32 candidate")
    parser.add_argument("--triple-id")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Validate contracts and pairing plan only")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=False)
    run_path = args.output / "run.json"
    started = time.perf_counter()
    record = {"schema_version": 2, "status": "started", "dry_run": args.dry_run,
              "started_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
              "prefix_chunks": args.prefix_chunks, "prefix_length": 48,
              "candidate_lengths": [32, 48, 64], "continuation_length": 48, "overlap": 8,
              "evaluation_status": "unscored; ground truth is never loaded by this collector"}
    write_json(run_path, record)
    try:
        if args.prefix_chunks < 1:
            raise ValueError("prefix-chunks must be positive")
        record["runner_commit"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        record["runner_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        images, uv, query_ids, source_ids, input_info = load_inputs(args.manifest)
        manifest = SequenceManifest.from_dict(json.loads(args.sequence_manifest.read_text()))
        if manifest.manifest_version not in ("0.2", "0.3"):
            raise ValueError("collect_triples requires an explicit version 0.2 sequence manifest")
        frames = validate_execution_inputs(images, uv, query_ids, source_ids, manifest)
        endpoint = frames[-1] if args.endpoint_frame is None else args.endpoint_frame
        if endpoint not in frames:
            raise ValueError("endpoint-frame is not one of the selected source frame IDs")
        count = frames.index(endpoint) + 1
        images, source_ids = images[:count], source_ids[:count]
        frames = frames[:count]
        manifest = replace(manifest, frame_ids=frames)
        record["candidate_lengths"] = list(manifest.lengths)
        prefix_lengths = None
        if args.prefix_plan:
            import hashlib
            if args.prefix_chunks != 1 or manifest.manifest_version != "0.3":
                raise ValueError("prefix-plan requires v0.3 and no prefix-chunks override")
            plan_bytes = args.prefix_plan.read_bytes()
            plan = json.loads(plan_bytes)
            if plan.get("sequence_id", manifest.sequence_id) != manifest.sequence_id:
                raise ValueError("prefix plan sequence differs from execution")
            expected_manifest_hash = plan.get("sequence_manifest_sha256")
            if expected_manifest_hash and expected_manifest_hash != hashlib.sha256(args.sequence_manifest.read_bytes()).hexdigest():
                raise ValueError("prefix plan manifest hash differs from execution")
            prefix_lengths = validate_prefix_lengths(plan["prefix_lengths"])
            if len(prefix_lengths) < 3:
                raise ValueError("mixed-history states require at least three completed chunks")
            if plan.get("model_endpoint", count - 1) != count - 1:
                raise ValueError("prefix plan endpoint differs from execution")
            record.update(prefix_plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                          frozen_job=plan, prefix_lengths=prefix_lengths,
                          prefix_chunks=len(prefix_lengths), prefix_length=None,
                          scoring_mode="all_new")
        prefix_end = history_end(prefix_lengths) if prefix_lengths else 47 + 40 * (args.prefix_chunks - 1)
        candidate_start = prefix_end - 8 + 1
        if candidate_start + max(manifest.lengths) > count:
            raise ValueError("common endpoint must contain full 32,48,64 candidates after the prefix")
        scoring_start = (frames[prefix_end + 1 if prefix_lengths else candidate_start + (32 if manifest.manifest_version == "0.2" else max(manifest.lengths))] if args.scoring_start_frame is None
                         else args.scoring_start_frame)
        if scoring_start not in frames[candidate_start:]:
            raise ValueError("scoring-start-frame must lie in the exported candidate/continuation interval")
        scoring_frames = frames[frames.index(scoring_start):]
        if prefix_lengths and scoring_frames != frames[prefix_end + 1:]:
            raise ValueError("mixed histories require every all-new frame, excluding overlap")
        record.update(input=input_info, sequence_manifest=manifest.to_dict(),
                      source_frame_ids=frames, frame_count=count, query_count=len(query_ids),
                      processed_execution_images_sha256=array_sha256(images),
                      model_prefix_end=prefix_end, source_prefix_end=frames[prefix_end],
                      candidate_start_frame=frames[candidate_start], endpoint_frame=endpoint,
                      scoring_frame_ids=scoring_frames,
                      timing_notes="Shared predicted prefix charged once; each branch includes candidate and all continuation. No warmup pass.")
        write_json(run_path, record)
        if args.dry_run:
            record.update(status="inputs_validated_no_inference",
                          finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(run_path, record)
            print(json.dumps({"status": record["status"], "frames": count,
                              "queries": len(query_ids), "run": str(run_path)}, indent=2))
            return

        if prefix_lengths:
            import hashlib
            if args.launch_receipt is None:
                raise ValueError("real mixed-history inference requires a verified launch-receipt")
            raw_receipt = args.launch_receipt.read_bytes()
            blockers = launch_blockers(json.loads(raw_receipt))
            if blockers:
                raise ValueError("redesign launch blocked: " + ", ".join(blockers))
            record["launch_receipt_sha256"] = hashlib.sha256(raw_receipt).hexdigest()
            write_json(run_path, record)

        import torch
        from adaptive_point4d.backbone import load_frozen
        from adaptive_point4d.handoff import TrackerSession

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        lock = json.loads((ROOT / "configs/upstream.json").read_text())
        loading_start = time.perf_counter()
        model, hardware = load_frozen(args.upstream_root, args.checkpoint, lock)
        record.update(upstream_lock=lock, hardware=hardware,
                      model_loading_seconds=time.perf_counter() - loading_start)
        record["event_log"] = "events.jsonl"
        write_json(run_path, record)

        def journal_event(event):
            with (args.output / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")

        def journal_pass(stage, index, chunk, snapshot):
            save_triple_pass(args.output, stage, index, chunk, frames)

        def journal_prefix(snapshot, history):
            import hashlib
            save_incoming_state(args.output, snapshot)
            history.update(query_ids=query_ids, source_frame_ids=frames[:snapshot.end_frame+1],
                           model_frame_ids=list(range(snapshot.end_frame+1)),
                           raw_prefix_file_sha256={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((args.output/'shared_prefix').glob('pass_*.npz'))},
                           incoming_state_file_sha256=hashlib.sha256((args.output/'incoming_state.npz').read_bytes()).hexdigest())
            write_json(args.output / "history.json", history)

        execution_started = time.perf_counter()
        collection = collect_triple(TrackerSession(model, images, uv, overlap=8), manifest, frames,
                                  prefix_chunks=args.prefix_chunks,
                                  prefix_lengths=prefix_lengths, on_prefix=journal_prefix,
                                  scoring_frame_ids=scoring_frames, triple_id=args.triple_id,
                                  on_event=journal_event, on_pass=journal_pass)
        execution_wall_seconds = time.perf_counter() - execution_started
        collection.prefix_costs.require_measured()
        for branch in collection.triple.branches.values():
            branch.costs.require_measured()
        write_triple_outputs(args.output, collection, frames)
        record.update(
            status="completed", incoming_state_id=collection.triple.incoming_state_id,
            shared_prefix_costs=collection.prefix_costs.to_dict(),
            branch_32_costs=collection.triple.branch_32.costs.to_dict(),
            branch_48_costs=collection.triple.branch_48.costs.to_dict(),
            branch_64_costs=collection.triple.branch_64.costs.to_dict(),
            branch_costs={str(n): branch.costs.to_dict() for n, branch in collection.triple.branches.items()},
            collection_wall_seconds_including_snapshot_and_journal_overhead=execution_wall_seconds,
            triple_collection_runtime_s=(collection.prefix_costs.runtime_s
                                         + collection.triple.branch_32.costs.runtime_s
                                         + collection.triple.branch_48.costs.runtime_s
                                         + collection.triple.branch_64.costs.runtime_s
                                         + sum(b.costs.runtime_s for n,b in collection.triple.branches.items() if n > 64)),
            outputs={"triple": "triple_record.json", "passes": "pass_ledger.json"},
            end_to_end_seconds=time.perf_counter() - started,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(run_path, record)
        print(json.dumps({"status": "completed", "run": str(run_path),
                          "triple": str(args.output / "triple_record.json")}, indent=2))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error),
                      elapsed_seconds_including_loading=time.perf_counter() - started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(run_path, record)
        raise


if __name__ == "__main__":
    main()
