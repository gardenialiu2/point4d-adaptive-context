#!/usr/bin/env python3
"""Score common-endpoint 32/48/64 candidates with the existing Part B metrics.

Hindsight choices are diagnostic labels only. Cost remains separate from error;
this script performs no scheduler training, policy tuning, or new metric math.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    THREE_WAY_VERSION, GroundTruth, SequenceManifest, load_triple_record,
    validate_manifest, validate_triple_record,
)
from adaptive_point4d.metrics import score_chunk_result  # noqa: E402


def score_triple(triple, ground_truth, manifest, *, require_costs=True):
    validate_manifest(manifest)
    validate_triple_record(triple)
    if manifest.manifest_version != THREE_WAY_VERSION:
        raise ValueError("three-way scoring requires an explicit version 0.2 manifest")
    if manifest.sequence_id != triple.sequence_id or ground_truth.sequence_id != triple.sequence_id:
        raise ValueError("manifest, triple, and annotations must name the same sequence")
    query_ids = [query.query_id for query in manifest.queries]
    if query_ids != triple.query_ids or ground_truth.query_ids != triple.query_ids:
        raise ValueError("manifest, triple, and annotation query order must match exactly")
    if manifest.coordinate_frame != ground_truth.coordinate_frame:
        raise ValueError("manifest and annotations use different coordinate frames")
    if any(frame not in manifest.frame_ids for frame in triple.scoring_frame_ids):
        raise ValueError("scoring frames fall outside the declared sequence manifest")
    scores, coverage = {}, {}
    for length, branch in triple.branches.items():
        if require_costs:
            branch.costs.require_measured()
        scores[str(length)] = score_chunk_result(
            branch, ground_truth, triple.scoring_frame_ids, triple.query_ids).to_dict()
        summary = scores[str(length)]
        n_valid, n_missing = summary["n_valid"], summary["n_missing_pred"]
        rows = {frame: index for index, frame in enumerate(branch.frame_ids)}
        scored_predictions = branch.trajectories_global[[rows[frame] for frame in triple.scoring_frame_ids]]
        n_nonfinite = int((~np.isfinite(scored_predictions).all(axis=-1)).sum())
        reasons = []
        if n_valid == 0:
            reasons.append("no_valid_annotations")
        if n_missing:
            reasons.append("missing_predictions_on_valid_annotations")
        if n_nonfinite:
            reasons.append("nonfinite_predictions_on_scoring_frames")
        if summary["epe"] is None or not np.isfinite(summary["epe"]):
            reasons.append("no_finite_epe")
        coverage[str(length)] = {
            "n_valid_annotations": n_valid, "n_missing_predictions": n_missing,
            "n_present_predictions": n_valid - n_missing,
            "valid_annotation_coverage": (n_valid - n_missing) / n_valid if n_valid else None,
            "n_nonfinite_scoring_predictions": n_nonfinite,
            "hindsight_eligible": not reasons, "ineligibility_reasons": reasons,
        }
    errors = {length: summary["epe"] for length, summary in scores.items()}
    finite = {int(length): value for length, value in errors.items()
              if coverage[length]["hindsight_eligible"]}
    minimum = min(finite.values()) if finite else None
    winners = [length for length, error in finite.items() if abs(error - minimum) <= 1e-8] if finite else []
    return {"score_version": THREE_WAY_VERSION, "triple_id": triple.triple_id,
        "sequence_id": triple.sequence_id, "split": manifest.split,
        "incoming_state_id": triple.incoming_state_id, "query_ids": triple.query_ids,
        "scoring_frame_ids": triple.scoring_frame_ids, "endpoint_frame": triple.endpoint_frame,
        "error_32": errors["32"], "error_48": errors["48"], "error_64": errors["64"],
        "branch_coverage": coverage,
        "hindsight_eligible_lengths": list(finite),
        "hindsight_eligibility_policy": "Positive valid annotation count, complete valid-annotation coverage, no nonfinite scoring predictions, and finite EPE; raw Part B metric summaries are retained unchanged.",
        "scores": scores, "costs": {str(length): branch.costs.to_dict()
                                     for length, branch in triple.branches.items()},
        "cost_scope": "Candidate and fixed-48 continuation per branch. Shared prefix and model loading remain separately recorded in collection run.json.",
        "hindsight_best_lengths": winners,
        "hindsight_choice": str(winners[0]) if len(winners) == 1 else "tie" if winners else "unknown",
        "hindsight_is_diagnostic": True,
        "measured_costs": all(branch.costs.measured for branch in triple.branches.values()),
        "notes": "Existing Part B score_chunk_result on identical frames/query IDs. One sequence-scale fit per branch. Costs are separate; no policy or scheduler has been fitted."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triple", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", "--output", dest="out", type=Path, required=True,
                        help="New JSON file; existing results are refused")
    parser.add_argument("--allow-unmeasured", action="store_true",
                        help="Explicitly permit synthetic contract checks; never label their costs measured")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    triple = load_triple_record(args.triple)
    ground_truth = GroundTruth.from_dict(json.loads(args.ground_truth.read_text()))
    manifest = SequenceManifest.from_dict(json.loads(args.manifest.read_text()))
    payload = score_triple(triple, ground_truth, manifest, require_costs=not args.allow_unmeasured)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(text)
    print(json.dumps({"triple_id": triple.triple_id, "hindsight_is_diagnostic": True,
                      "scores": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
