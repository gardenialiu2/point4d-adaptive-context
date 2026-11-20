#!/usr/bin/env python3
"""Summarize a completed session-3 archive using result JSON only.

No annotations, raw tracks, images, checkpoints, training, or policy fitting are
needed. Two development scenes and six overlapping diagnostic rows are not a
held-out benchmark. Every repeated prefix, candidate, continuation, baseline
pass, and baseline warmup is charged; correctness-gate command wall time is
reported separately from measured comparison-pass timings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

LENGTHS = (32, 48, 64)
BOUNDARIES = (40, 80, 120)


def _read(path):
    return json.loads(path.read_text())


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _relative(root, name):
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("result output references must be relative to the session directory")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("result reference escapes the session directory")
    return path


def _provenance(root, *paths):
    return [{"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in paths]


def _completed(run, name):
    if run.get("status") != "completed" or run.get("dry_run") is True:
        raise ValueError(f"{name} must be a completed inference run")


def _baseline_cost(cost):
    calls = cost.get("encoder_calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("baseline cost must list every actual encoder window")
    encoded = sum(call["length"] for call in calls)
    if encoded != cost["encoded_frames"] or cost["handoff_count"] != len(calls) - 1:
        raise ValueError("baseline encoder-frame/pass accounting differs")
    return {"runtime_s": _number(cost["tracking_seconds"], "tracking_seconds"),
            "n_passes": len(calls), "encoded_frames": encoded,
            "peak_allocated_gib": _number(cost["peak_cuda_allocated_bytes"], "allocated bytes") / 2**30,
            "peak_reserved_gib": _number(cost["peak_cuda_reserved_bytes"], "reserved bytes") / 2**30,
            "windows": [{key: call[key] for key in ("start", "end", "length")} for call in calls]}


def _pass_cost(passes):
    result = {"runtime_s": 0., "n_passes": 0, "encoded_frames": 0,
              "peak_allocated_gib": 0., "peak_reserved_gib": 0.}
    for chunk in passes:
        cost = chunk["costs"]
        if cost.get("measured") is not True or cost.get("n_passes") != 1:
            raise ValueError("each completed triple pass must have one measured cost record")
        if cost["encoded_frames"] != chunk["length"]:
            raise ValueError("triple encoded-frame count differs from its window")
        if (chunk["end"] - chunk["start"] + 1 != chunk["length"]
                or chunk["model_end"] - chunk["model_start"] + 1 != chunk["length"]):
            raise ValueError("triple window span differs from its declared length")
        result["runtime_s"] += _number(cost["runtime_s"], "pass runtime")
        result["n_passes"] += 1
        result["encoded_frames"] += chunk["length"]
        result["peak_allocated_gib"] = max(result["peak_allocated_gib"], _number(cost["peak_cuda_allocated_bytes"], "allocated bytes") / 2**30)
        result["peak_reserved_gib"] = max(result["peak_reserved_gib"], _number(cost["peak_cuda_reserved_bytes"], "reserved bytes") / 2**30)
    return result


def _check_cost(measured, declared):
    if (declared.get("measured") is not True or declared.get("n_passes") != measured["n_passes"]
            or not math.isclose(_number(declared.get("runtime_s"), "declared runtime"), measured["runtime_s"], abs_tol=1e-6)
            or not math.isclose(_number(declared.get("peak_memory_mb"), "declared memory"), measured["peak_allocated_gib"] * 1024, abs_tol=1e-6)):
        raise ValueError("declared triple costs differ from the complete pass ledger")


def _check_diagnostic(score):
    if score.get("hindsight_is_diagnostic") is not True or score.get("measured_costs") is not True:
        raise ValueError("triple scores must be measured diagnostic results")
    coverage = score["branch_coverage"]
    eligible = []
    for length in LENGTHS:
        row = coverage[str(length)]
        error = score[f"error_{length}"]
        full = (row["n_valid_annotations"] > 0 and row["n_missing_predictions"] == 0
                and row["n_nonfinite_scoring_predictions"] == 0 and row["valid_annotation_coverage"] == 1
                and error is not None and math.isfinite(error))
        if row["hindsight_eligible"] != full:
            raise ValueError("hindsight eligibility differs from recorded coverage")
        if full:
            eligible.append(length)
    if eligible != score["hindsight_eligible_lengths"]:
        raise ValueError("eligible action list differs from branch coverage")
    minimum = min((score[f"error_{length}"] for length in eligible), default=None)
    winners = [length for length in eligible if abs(score[f"error_{length}"] - minimum) <= 1e-8] if eligible else []
    choice = str(winners[0]) if len(winners) == 1 else "tie" if winners else "unknown"
    if winners != score["hindsight_best_lengths"] or choice != score["hindsight_choice"]:
        raise ValueError("hindsight winners differ from eligible diagnostic scores")
    return choice


def summarize(session_output):
    root = Path(session_output).resolve()
    execution_path = root / "execution.json"
    execution = _read(execution_path)
    if execution.get("status") != "completed":
        raise ValueError("session execution.json must be completed; partial batches are not summarized as final")
    if execution.get("source_only_no_training") is not True:
        raise ValueError("execution receipt must explicitly identify the source-only/no-training batch")
    commands = execution["commands"]
    if any(command.get("status") != "completed" or command.get("returncode") != 0 for command in commands):
        raise ValueError("a completed session cannot contain failed/incomplete commands")
    clips = [clip["key"] for clip in execution["clips"]]
    if len(clips) != 2 or len(set(clips)) != 2:
        raise ValueError("session-3 summary expects exactly two declared development clips")
    baseline_entries, triple_entries = execution["baselines"], execution["triples"]
    if ({(entry["clip"], entry["length"]) for entry in baseline_entries} != {(clip, length) for clip in clips for length in LENGTHS}
            or len(baseline_entries) != 6
            or {(entry["clip"], entry["boundary"]) for entry in triple_entries} != {(clip, boundary) for clip in clips for boundary in BOUNDARIES}
            or len(triple_entries) != 6):
        raise ValueError("completed session must include six baselines and six declared triple rows")
    baselines, triples = [], []
    winners = {clip: {key: 0 for key in ("32", "48", "64", "tie", "unknown")} for clip in clips}
    families = {clip: set() for clip in clips}
    for entry in baseline_entries:
        folder = _relative(root, entry["output"])
        run_path, score_path = folder / "run.json", folder / "score.json"
        run, score = _read(run_path), _read(score_path)
        _completed(run, entry["output"])
        if run != entry["run"] or score != entry["score"]:
            raise ValueError("baseline files differ from the completed execution receipt")
        if score.get("split") not in {"train", "val"} or score.get("measured_costs") is not True:
            raise ValueError("baseline is not a measured development result")
        if run["chunk_size"] != entry["length"] or run["overlap"] != 8:
            raise ValueError("baseline action/overlap differs from the approved declaration")
        warmup_count = run["warmup_runs"]
        if warmup_count not in (0, 1) or bool(run.get("warmup_costs")) != bool(warmup_count):
            raise ValueError("baseline warmup accounting is incomplete")
        baselines.append({"clip": entry["clip"], "length": entry["length"],
            "score": score["score"], "frame_count": run["frame_count"], "query_count": run["query_count"],
            "tracking": _baseline_cost(run["costs"]),
            "warmup": _baseline_cost(run["warmup_costs"]) if warmup_count else None,
            "warmup_runs": warmup_count, "model_loading_seconds": _number(run["model_loading_seconds"], "model loading"),
            "provenance": _provenance(root, run_path, score_path)})
    for entry in triple_entries:
        folder = _relative(root, entry["output"])
        paths = [folder / name for name in ("run.json", "score.json", "pass_ledger.json", "triple_record.json")]
        run, score, ledger, record = [_read(path) for path in paths]
        _completed(run, entry["output"])
        if score != entry["score"] or score.get("split") not in {"train", "val"}:
            raise ValueError("triple scores differ from the completed development receipt")
        choice = _check_diagnostic(score)
        if set(ledger) != {"shared_prefix", "branch_32", "branch_48", "branch_64"}:
            raise ValueError("triple pass ledger has missing/unaccounted stages")
        for key in ("incoming_state_id", "scoring_frame_ids", "endpoint_frame"):
            if score[key] != run[key] or score[key] != record[key]:
                raise ValueError(f"triple common {key} differs across run, score, and record")
        if score["triple_id"] != record["triple_id"] or score["sequence_id"] != run["sequence_manifest"]["sequence_id"]:
            raise ValueError("triple identities differ across artifacts")
        if score["query_ids"] != record["query_ids"] or score["query_ids"] != [query["query_id"] for query in run["sequence_manifest"]["queries"]]:
            raise ValueError("triple query identities/order differ across artifacts")
        families[entry["clip"]].add(run["sequence_manifest"]["scene_family_id"])
        prefix = _pass_cost(ledger["shared_prefix"])
        if len(ledger["shared_prefix"]) != run["prefix_chunks"]:
            raise ValueError("shared prefix pass count differs")
        _check_cost(prefix, run["shared_prefix_costs"])
        branches = {}
        for length in LENGTHS:
            passes = ledger[f"branch_{length}"]
            if not passes or passes[0]["length"] != length or passes[0]["terminal"]:
                raise ValueError("a triple candidate must be full length")
            if passes[0]["start"] != run["candidate_start_frame"] or passes[-1]["end"] != score["endpoint_frame"]:
                raise ValueError("branch does not share the recorded start/endpoint")
            for index, chunk in enumerate(passes[1:], 1):
                if (chunk["length"] > 48 or (not chunk["terminal"] and chunk["length"] != 48)
                        or chunk["start"] != passes[index - 1]["end"] - 7
                        or chunk["terminal"] and index != len(passes) - 1):
                    raise ValueError("invalid fixed-48 continuation ledger")
            total = _pass_cost(passes)
            _check_cost(total, run[f"branch_{length}_costs"])
            _check_cost(total, score["costs"][str(length)])
            branches[str(length)] = {"candidate": _pass_cost(passes[:1]),
                                     "continuation": _pass_cost(passes[1:]), "all_passes": total}
        pass_runtime = prefix["runtime_s"] + sum(branch["all_passes"]["runtime_s"] for branch in branches.values())
        declared_runtime = _number(run["triple_collection_runtime_s"], "triple_collection_runtime_s")
        if not math.isclose(pass_runtime, declared_runtime, abs_tol=1e-6):
            raise ValueError("measured pass runtime sum differs from triple_collection_runtime_s")
        winners[entry["clip"]][choice] += 1
        triples.append({"clip": entry["clip"], "boundary": entry["boundary"], "triple_id": score["triple_id"],
            "incoming_state_id": score["incoming_state_id"], "query_ids": score["query_ids"],
            "scoring_frame_ids": list(score["scoring_frame_ids"]), "endpoint_frame": score["endpoint_frame"],
            "errors": {str(length): score[f"error_{length}"] for length in LENGTHS}, "scores": score["scores"],
            "branch_coverage": score["branch_coverage"], "hindsight_eligible_lengths": score["hindsight_eligible_lengths"],
            "hindsight_best_lengths": score["hindsight_best_lengths"], "hindsight_choice": choice,
            "shared_prefix": prefix, "branches": branches,
            "triple_collection_runtime_s": declared_runtime,
            "collection_wall_seconds_including_snapshot_and_journal_overhead": _number(
                run["collection_wall_seconds_including_snapshot_and_journal_overhead"], "collection wall seconds"),
            "end_to_end_seconds": _number(run["end_to_end_seconds"], "end-to-end seconds"),
            "model_loading_seconds": _number(run["model_loading_seconds"], "model loading"),
            "provenance": _provenance(root, *paths)})
    if any(len(value) != 1 for value in families.values()) or len(set.union(*families.values())) != 2:
        raise ValueError("declared development clips do not represent two distinct scene families")
    tracking = [row["tracking"] for row in baselines]
    warmups = [row["warmup"] for row in baselines if row["warmup"] is not None]
    prefixes = [row["shared_prefix"] for row in triples]
    candidates = {str(length): [row["branches"][str(length)]["candidate"] for row in triples] for length in LENGTHS}
    continuations = {str(length): [row["branches"][str(length)]["continuation"] for row in triples] for length in LENGTHS}
    def totals(rows):
        return {key: sum(row[key] for row in rows) for key in ("runtime_s", "n_passes", "encoded_frames")}
    all_passes = tracking + warmups + prefixes + sum(candidates.values(), []) + sum(continuations.values(), [])
    return {"summary_version": 1, "status": "completed", "executed_commit": execution["executed_commit"],
        "scope": {"development_scene_count": 2, "development_clips": clips, "overlapping_diagnostic_rows": 6,
                  "held_out_evaluation": False, "scheduler_trained": False, "policy_fitted": False,
                  "independence_note": "Three temporal rows per scene overlap and share the same scene; six rows are not six independent videos."},
        "baselines": baselines, "triples": triples, "diagnostic_winner_counts_per_clip": winners,
        "cost_totals": {"baseline_tracking": totals(tracking), "baseline_warmup": totals(warmups),
            "recomputed_shared_prefixes": totals(prefixes),
            "candidates_by_length": {key: totals(rows) for key, rows in candidates.items()},
            "continuations_by_length": {key: totals(rows) for key, rows in continuations.items()},
            "comparison_passes_including_warmup": totals(all_passes),
            "triple_measured_pass_runtime_seconds": sum(row["triple_collection_runtime_s"] for row in triples),
            "triple_collection_wall_seconds_including_snapshot_and_journal_overhead": sum(
                row["collection_wall_seconds_including_snapshot_and_journal_overhead"] for row in triples),
            "triple_end_to_end_seconds": sum(row["end_to_end_seconds"] for row in triples),
            "model_loading_seconds": sum(row["model_loading_seconds"] for row in baselines + triples),
            "all_gpu_command_wall_seconds_including_correctness_gates": sum(_number(command["wall_seconds"], "command wall") for command in commands if command["gpu_inference"]),
            "correctness_gate_commands": [{key: command[key] for key in ("name", "wall_seconds", "log")} for command in commands if command["gpu_inference"] and command["name"].endswith("gpu-correctness")],
            "flops": None, "flops_status": "unmeasured; frame counts and runtime are not FLOPs",
            "timing_scope": "Measured comparison passes include every repeated prefix and warmup. Triple collection wall time additionally includes snapshot preparation/copying and pass journaling; triple end-to-end time additionally includes input preparation, model loading, and final output serialization. These timing scopes overlap and must not be added together. Correctness-gate internal pass costs are outside comparison totals; their command wall time is retained separately and in all-GPU command wall time."},
        "provenance": _provenance(root, execution_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-output", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New summary JSON; existing files are refused")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    text = json.dumps(summarize(args.session_output), indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(text)
    print(json.dumps({"status": "completed", "summary": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
