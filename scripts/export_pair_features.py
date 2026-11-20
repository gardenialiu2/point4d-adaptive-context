#!/usr/bin/env python3
"""Export decision-time features from two allowed raw passes, without labels.

previous_accepted uses only the last shared-prefix pass. standard_pass uses only
the first branch_48 candidate pass. Continued/stitched branches are never read.
Actual stage state IDs come from the collector's pass_completed event journal.
This command is CPU-only and requires neither model weights nor ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    ChunkResult, ChunkWindow, SequenceManifest, validate_chunk_result,
)
from adaptive_point4d.features import extract_confidence_features  # noqa: E402
from adaptive_point4d.paired_runner import aggregate_pass_costs  # noqa: E402


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _completion(events, stage, index):
    matches = [event for event in events if event.get("event") == "pass_completed"
               and event.get("stage") == stage and event.get("pass_index") == index]
    if len(matches) != 1:
        raise ValueError(f"need exactly one pass_completed event for {stage}[{index}]")
    event = matches[0]
    if any(not isinstance(event.get(key), str) or not event[key] for key in ("input_state_id", "output_state_id")):
        raise ValueError(f"missing actual state IDs for {stage}[{index}]")
    return event


def _scoped_result(pair_dir, run, manifest, entry, event, availability):
    raw_name = entry["raw_output"]
    if not isinstance(raw_name, str) or Path(raw_name).is_absolute():
        raise ValueError("raw_output must be relative to the pair directory")
    raw_path = (pair_dir / raw_name).resolve()
    if not raw_path.is_relative_to(pair_dir):
        raise ValueError("raw_output escapes the pair directory")
    source_ids = np.asarray(run["source_frame_ids"], dtype=np.int64)
    if source_ids.tolist() != manifest.frame_ids:
        raise ValueError("run and sequence manifest source frame IDs differ")
    start, end = entry["model_start"], entry["model_end"]
    if (type(start) is not int or type(end) is not int or not 0 <= start <= end < len(source_ids)
            or entry["length"] != end - start + 1):
        raise ValueError("invalid raw pass model span")
    frames = source_ids[start:end + 1]
    if (entry["start"], entry["end"]) != (int(frames[0]), int(frames[-1])):
        raise ValueError("ledger source/model frame mapping differs")
    if (event.get("start"), event.get("end")) != (entry["start"], entry["end"]):
        raise ValueError("event and ledger pass windows differ")
    if event.get("costs") != entry["costs"]:
        raise ValueError("event and ledger pass costs differ")
    with np.load(raw_path, allow_pickle=False) as raw:
        if not np.array_equal(raw["frame_ids"], frames):
            raise ValueError("raw pass source frame IDs differ from ledger")
        if not np.array_equal(raw["model_frame_ids"], np.arange(start, end + 1)):
            raise ValueError("raw pass model frame IDs differ from ledger")
        traj = np.array(raw["traj_global"], copy=True)
        confidence = np.array(raw["confidence"], copy=True)
    role = "candidate" if availability == "standard_pass" else "fixed"
    result = ChunkResult(
        result_version="0.1", sequence_id=manifest.sequence_id,
        state_id=event["output_state_id"], config_id=f"feature_scope:{availability}",
        length=entry["length"], overlap=manifest.overlap,
        candidate_start=entry["start"], candidate_end=entry["end"], terminal=entry["terminal"],
        frame_ids=frames.tolist(), query_ids=[query.query_id for query in manifest.queries],
        trajectories_global=traj, confidence=confidence,
        windows=[ChunkWindow(entry["start"], entry["end"], entry["length"], role, entry["terminal"])],
        costs=aggregate_pass_costs([SimpleNamespace(costs=entry["costs"])]),
        coordinate_frame=manifest.coordinate_frame, input_state_id=event["input_state_id"],
        optional_signals={"model_frame_ids": list(range(start, end + 1)),
                          "raw_pass_scope": availability},
    )
    validate_chunk_result(result)
    return result, {"raw_output": raw_name, "raw_sha256": _sha(raw_path),
                    "input_state_id": event["input_state_id"], "output_state_id": event["output_state_id"],
                    "source_start": entry["start"], "source_end": entry["end"],
                    "costs": dict(entry["costs"])}


def export_features(pair_output, output, *, config=ROOT / "configs/policy_defaults.json"):
    pair_dir = Path(pair_output).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    index_path = output / "export.json"
    index = {"schema_version": 1, "status": "started", "pair_output": str(pair_dir),
             "ground_truth_loaded": False,
             "scope": "latest shared-prefix raw pass and first branch_48 raw candidate only"}
    _write(index_path, index)
    try:
        run = _read(pair_dir / "run.json")
        if run.get("status") != "completed" or run.get("dry_run") is True:
            raise ValueError("feature export requires a completed real pair collection")
        manifest = SequenceManifest.from_dict(run["sequence_manifest"])
        pair = _read(pair_dir / "paired_record.json")
        incoming = run.get("incoming_state_id")
        if not isinstance(incoming, str) or not incoming or pair.get("incoming_state_id") != incoming:
            raise ValueError("run and pair incoming state IDs differ or are missing")
        query_ids = [query.query_id for query in manifest.queries]
        if pair.get("query_ids") != query_ids or pair.get("sequence_id") != manifest.sequence_id:
            raise ValueError("run and pair sequence/query identities differ")
        ledger = _read(pair_dir / "pass_ledger.json")
        if not ledger.get("shared_prefix") or not ledger.get("branch_48"):
            raise ValueError("pair ledger lacks the required allowed passes")
        events = [json.loads(line) for line in (pair_dir / "events.jsonl").read_text().splitlines() if line.strip()]
        prefix_index = len(ledger["shared_prefix"]) - 1
        previous_event = _completion(events, "shared_prefix", prefix_index)
        standard_event = _completion(events, "branch_48", 0)
        if previous_event["output_state_id"] != incoming or standard_event["input_state_id"] != incoming:
            raise ValueError("allowed pass events do not share the recorded incoming state")
        config_path = Path(config).resolve()
        cfg = _read(config_path)
        low, quantile = cfg["low_confidence_threshold"], cfg["lower_quantile"]
        if (cfg.get("threshold_tuned") is not False or isinstance(low, bool) or isinstance(quantile, bool)
                or not np.isfinite(low) or not np.isfinite(quantile) or not 0 <= quantile <= 1):
            raise ValueError("export needs a finite declared threshold, valid quantile, and threshold_tuned=false")
        feature_config = {"config_version": cfg.get("config_version"),
                          "low_confidence_threshold": float(low), "lower_quantile": float(quantile),
                          "threshold_tuned": False, "config_sha256": _sha(config_path),
                          "confidence_semantics": "uncalibrated Point4D score, not a probability",
                          "tuning_status": "fixed untuned placeholder; no labels or continuation used"}
        _write(output / "feature_config.json", feature_config)
        index.update(pair_id=pair["pair_id"], sequence_id=manifest.sequence_id,
                     incoming_state_id=incoming, query_ids=query_ids,
                     feature_config="feature_config.json", stages={})
        sources = [("previous_accepted", ledger["shared_prefix"][-1], previous_event),
                   ("standard_pass", ledger["branch_48"][0], standard_event)]
        for availability, entry, event in sources:
            result, provenance = _scoped_result(pair_dir, run, manifest, entry, event, availability)
            if availability == "standard_pass" and result.length != 48:
                raise ValueError("standard_pass must be the actual full 48-frame candidate")
            folder = output / availability
            folder.mkdir()
            _write(folder / "chunk_result.json", result.to_dict())
            features = extract_confidence_features(result, availability,
                                                   low_threshold=float(low), lower_quantile=float(quantile))
            _write(folder / "features.json", features.to_dict())
            index["stages"][availability] = {
                **provenance, "decision_incoming_state_id": incoming,
                "chunk_result": f"{availability}/chunk_result.json", "features": f"{availability}/features.json"}
        index["status"] = "completed"
        _write(index_path, index)
        return index
    except Exception as error:
        index.update(status="failed", error_type=type(error).__name__, error=str(error))
        _write(index_path, index)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-output", type=Path, required=True, help="Completed collect_pairs.py output directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing outputs are refused")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/policy_defaults.json",
                        help="Fixed explicit untuned feature threshold/quantile configuration")
    args = parser.parse_args(argv)
    result = export_features(args.pair_output, args.output, config=args.config)
    print(json.dumps({"status": result["status"], "pair_id": result["pair_id"],
                      "export": str(args.output / "export.json")}, indent=2))


if __name__ == "__main__":
    main()
