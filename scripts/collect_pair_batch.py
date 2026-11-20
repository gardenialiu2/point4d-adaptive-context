#!/usr/bin/env python3
"""Run a finite, declared batch of independent paired-collection CLI jobs.

Batch JSON is {"schema_version": 1, "pairs": [...]}. Each pair declares
manifest, sequence_manifest, prefix_chunks, endpoint_frame, scoring_start_frame,
pair_id, and output. Input paths are relative to the batch JSON's directory
(absolute paths are also accepted). Output is a unique single directory name
under --output, never an input-relative path. No shell commands are accepted.

Every entry is first validated by collect_pairs.py --dry-run. Real collection
starts only after all validations succeed. The wall budget is checked before
each child job; a child already running is allowed to finish and retain its
outputs. This is a between-jobs deadline, not a hard timeout for an active GPU
pass. Each pair independently recomputes and charges its own predicted prefix.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR = ROOT / "scripts/collect_pairs.py"
FIELDS = {"manifest", "sequence_manifest", "prefix_chunks", "endpoint_frame",
          "scoring_start_frame", "pair_id", "output"}
STAGES = ("shared_prefix", "branch_48", "branch_64")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_plan(path: Path, max_pairs: int) -> dict:
    """Resolve a finite plan without creating outputs or executing a child."""
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 1:
        raise ValueError("max-pairs must be a positive integer")
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    if (not isinstance(raw, dict) or set(raw) != {"schema_version", "pairs"}
            or type(raw["schema_version"]) is not int or raw["schema_version"] != 1):
        raise ValueError("batch must contain schema_version=1 and pairs only")
    pairs = raw["pairs"]
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= max_pairs:
        raise ValueError(f"batch must declare between 1 and max-pairs={max_pairs} pairs")
    resolved, seen_ids, seen_outputs = [], set(), set()
    for index, entry in enumerate(pairs):
        if not isinstance(entry, dict) or set(entry) != FIELDS:
            raise ValueError(f"pair {index} must declare exactly {sorted(FIELDS)}")
        item = dict(entry)
        if (not isinstance(item["pair_id"], str) or not item["pair_id"].strip()
                or item["pair_id"] in seen_ids):
            raise ValueError("pair_id must be a unique nonempty string")
        leaf = item["output"]
        if (not isinstance(leaf, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", leaf)
                or leaf in {"validation", "logs"} or leaf in seen_outputs):
            raise ValueError("output must be a unique safe directory leaf, excluding validation/logs")
        for key in ("prefix_chunks", "endpoint_frame", "scoring_start_frame"):
            value = item[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "prefix_chunks" else 0):
                raise ValueError(f"{key} must be a {'positive' if key == 'prefix_chunks' else 'nonnegative'} integer")
        if item["scoring_start_frame"] > item["endpoint_frame"]:
            raise ValueError("scoring_start_frame must not follow endpoint_frame")
        for key in ("manifest", "sequence_manifest"):
            if not isinstance(item[key], str) or not item[key]:
                raise ValueError(f"{key} must be an input file path")
            source = (path.parent / item[key]).resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            item[key] = str(source)
            item[key + "_sha256"] = _hash(source)
        resolved.append(item)
        seen_ids.add(item["pair_id"])
        seen_outputs.add(leaf)
    return {"schema_version": 1, "batch_path": str(path), "batch_sha256": _hash(path), "max_pairs": max_pairs,
            "path_contract": "input paths relative to batch JSON; output leaf relative to batch output",
            "pairs": resolved}


def _command(entry, destination, *, dry_run, collector_script, seed, upstream_root, checkpoint):
    argv = [sys.executable, str(collector_script), "--manifest", entry["manifest"],
            "--sequence-manifest", entry["sequence_manifest"], "--output", str(destination),
            "--prefix-chunks", str(entry["prefix_chunks"]), "--endpoint-frame", str(entry["endpoint_frame"]),
            "--scoring-start-frame", str(entry["scoring_start_frame"]), "--pair-id", entry["pair_id"],
            "--seed", str(seed)]
    if dry_run:
        argv.append("--dry-run")
    if upstream_root is not None:
        argv += ["--upstream-root", str(Path(upstream_root).resolve())]
    if checkpoint is not None:
        argv += ["--checkpoint", str(Path(checkpoint).resolve())]
    return argv


def _execute(argv, log_path):
    with log_path.open("x") as stream:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=stream,
                              stderr=subprocess.STDOUT, cwd=ROOT, check=False).returncode


def _stage_summary(records):
    def nonnegative(value):
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None
    runtimes = [nonnegative(record.get("runtime_s")) for record in records]
    peaks = [nonnegative(record.get("peak_memory_mb")) for record in records]
    passes = [record.get("n_passes") for record in records]
    return {"runtime_s": sum(runtimes) if all(x is not None for x in runtimes) else None,
            "n_passes": sum(value for value in passes if type(value) is int and value > 0),
            "peak_memory_mib": max(peaks, default=0.) if all(x is not None for x in peaks) else None,
            "measured": (bool(records) and all(record.get("measured") is True for record in records)
                         and all(x is not None for x in runtimes + peaks)),
            "flops": None}


def summarize_costs(entries):
    """Sum each actually executed prefix and branch; expose partial failures."""
    stages = {stage: [] for stage in STAGES}
    loading = []
    failed_passes = []
    unknown = []
    for entry in entries:
        run = entry.get("collection_run")
        if run is None:
            if "collection_command" in entry and entry.get("status") == "failed":
                unknown.append({"pair_id": entry["pair_id"], "reason": "failed child did not write run.json"})
            continue
        if run.get("model_loading_seconds") is not None:
            loading.append(run["model_loading_seconds"])
        if run.get("status") == "completed":
            for stage in STAGES:
                cost = run.get(stage + "_costs")
                if not isinstance(cost, dict):
                    unknown.append({"pair_id": entry["pair_id"], "stage": stage,
                                    "reason": "completed child omitted its cost record"})
                else:
                    stages[stage].append(cost)
        else:
            for event in entry.get("collection_events", []):
                if event.get("event") == "pass_completed" and event.get("stage") in STAGES:
                    cost = event.get("costs", {})
                    memory = cost.get("peak_cuda_allocated_bytes")
                    stages[event["stage"]].append({
                        "runtime_s": cost.get("runtime_s"), "n_passes": cost.get("n_passes", 1),
                        "peak_memory_mb": memory / 2**20 if memory is not None else None,
                        "measured": cost.get("measured") is True,
                    })
                elif event.get("event") == "pass_failed":
                    failed_passes.append({"pair_id": entry["pair_id"], **event})
    result = {stage: _stage_summary(records) for stage, records in stages.items()}
    runtime = [result[stage]["runtime_s"] for stage in STAGES]
    result.update(completed_pass_runtime_s=sum(runtime) if all(x is not None for x in runtime) else None,
                  completed_pass_count=sum(result[stage]["n_passes"] for stage in STAGES),
                  model_loading_seconds=sum(loading),
                  failed_pass_attempts=failed_passes, unaccounted_cost_records=unknown,
                  failed_pass_wall_seconds=sum(x.get("wall_seconds", 0.) for x in failed_passes),
                  notes="Prefixes are recomputed and charged for every pair. Completed pass runtime excludes loading, validation, batch overhead, and failed attempts; these are separate. FLOPs remain unmeasured.")
    return result


def _require_complete_costs(run):
    for stage in STAGES:
        cost = run.get(stage + "_costs")
        if not isinstance(cost, dict):
            raise ValueError(f"completed child omitted {stage} costs")
        if (cost.get("measured") is not True or type(cost.get("n_passes")) is not int
                or cost["n_passes"] < 1):
            raise ValueError(f"completed child has invalid/unmeasured {stage} costs")
        for key in ("runtime_s", "peak_memory_mb"):
            value = cost.get(key)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"completed child omitted finite {stage}.{key}")


def _read_run(destination):
    path = destination / "run.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _read_events(destination):
    path = destination / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"event": "malformed_child_event", "line": line[:200]})
    return events


def run_batch(plan, output, *, dry_run=False, max_wall_seconds=1800., seed=0,
              upstream_root=None, checkpoint=None, collector_script=COLLECTOR, clock=None):
    """Execute a validated finite plan, journaling before and after every child."""
    if not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0:
        raise ValueError("max-wall-seconds must be finite and positive")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    clock = clock or time.monotonic
    started = clock()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    (output / "validation").mkdir()
    _write(output / "plan.json", plan)
    entries = [{"pair_id": pair["pair_id"], "output": pair["output"],
                "validation_status": "pending", "status": "pending"} for pair in plan["pairs"]]
    state = {"schema_version": 1, "status": "started", "dry_run": dry_run,
             "started_utc": _now(), "max_wall_seconds": max_wall_seconds, "seed": seed,
             "collector_script": str(Path(collector_script).resolve()),
             "collector_script_sha256": _hash(collector_script), "pairs": entries,
             "deadline_policy": "Check before each job; allow the active child to finish"}

    def save(event=None):
        state["elapsed_seconds"] = clock() - started
        state["costs"] = summarize_costs(entries)
        _write(output / "batch.json", state)
        if event is not None:
            with (output / "events.jsonl").open("a") as stream:
                stream.write(json.dumps({"at_utc": _now(), **event}, allow_nan=False) + "\n")

    save({"event": "batch_started", "pair_count": len(entries)})
    try:
        for phase in (["validation"] if dry_run else ["validation", "collection"]):
            state["phase"] = phase
            for index, (item, entry) in enumerate(zip(plan["pairs"], entries)):
                if clock() - started >= max_wall_seconds:
                    state.update(status="deadline_reached", finished_utc=_now())
                    save({"event": "deadline_reached", "phase": phase, "next_pair_id": item["pair_id"]})
                    return state
                for key in ("manifest", "sequence_manifest"):
                    if _hash(item[key]) != item[key + "_sha256"]:
                        raise ValueError(f"{item['pair_id']}: {key} changed after the plan was declared")
                if _hash(collector_script) != state["collector_script_sha256"]:
                    raise ValueError("collector script changed after the batch started")
                validating = phase == "validation"
                destination = output / "validation" / item["output"] if validating else output / item["output"]
                if destination.exists():
                    raise FileExistsError(destination)
                argv = _command(item, destination, dry_run=validating, collector_script=collector_script,
                                seed=seed, upstream_root=upstream_root, checkpoint=checkpoint)
                status_key = "validation_status" if validating else "status"
                entry[status_key] = "running"
                entry[phase + "_command"] = argv
                state["current_pair_id"] = item["pair_id"]
                save({"event": "job_started", "phase": phase, "pair_id": item["pair_id"], "argv": argv})
                job_started = clock()
                code = _execute(argv, output / "logs" / f"{index:03d}-{phase}.log")
                entry[phase + "_wall_seconds"] = clock() - job_started
                entry[phase + "_exit_code"] = code
                run = _read_run(destination)
                entry[phase + "_run"] = run
                if not validating:
                    entry["collection_events"] = _read_events(destination)
                expected_status = "inputs_validated_no_inference" if validating else "completed"
                success = code == 0 and run is not None and run.get("status") == expected_status
                if success and not validating:
                    _require_complete_costs(run)
                    validated = entry["validation_run"]
                    for key in ("source_frame_ids", "processed_execution_images_sha256", "sequence_manifest",
                                "candidate_start_frame", "endpoint_frame", "scoring_frame_ids"):
                        if run.get(key) != validated.get(key):
                            raise ValueError(f"{item['pair_id']}: real execution differs from validated {key}")
                entry[status_key] = "completed" if success else "failed"
                save({"event": "job_completed" if success else "job_failed", "phase": phase,
                      "pair_id": item["pair_id"], "exit_code": code})
                if not success:
                    state.update(status="failed", failed_pair_id=item["pair_id"], finished_utc=_now())
                    save({"event": "batch_failed", "phase": phase, "pair_id": item["pair_id"]})
                    return state
        state.update(status="inputs_validated_no_inference" if dry_run else "completed", finished_utc=_now())
        save({"event": "batch_completed", "status": state["status"]})
        return state
    except (Exception, KeyboardInterrupt) as error:
        for entry in entries:
            for key in ("status", "validation_status"):
                if entry[key] == "running":
                    entry[key] = "failed"
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error_type=type(error).__name__, error=str(error), finished_utc=_now())
        save({"event": "batch_stopped", "error_type": type(error).__name__, "error": str(error)})
        if isinstance(error, KeyboardInterrupt):
            raise
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the immutable plan, statuses, and child results")
    parser.add_argument("--max-pairs", type=int, default=3, help="Hard cap; reject a larger declared batch before any job")
    parser.add_argument("--max-wall-seconds", type=float, default=1800., help="Between-jobs wall deadline, including prevalidation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Run the existing collector's input/plan checks only")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.batch, args.max_pairs)
        state = run_batch(plan, args.output, dry_run=args.dry_run,
                          max_wall_seconds=args.max_wall_seconds, seed=args.seed,
                          upstream_root=args.upstream_root, checkpoint=args.checkpoint)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(json.dumps({"status": state["status"], "batch": str(args.output.resolve() / "batch.json")}, indent=2))
    return 0 if state["status"] in {"completed", "inputs_validated_no_inference"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
