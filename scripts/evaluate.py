#!/usr/bin/env python3
"""Score one Part A chunk result against a ground-truth file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    ChunkResult,
    GroundTruth,
    SequenceManifest,
    load_json,
    save_json,
)
from adaptive_point4d.metrics import score_chunk_result  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--require-costs",
        action="store_true",
        help="Reject a result whose runtime and peak memory were not measured.",
    )
    args = parser.parse_args()

    manifest = SequenceManifest.from_dict(load_json(args.manifest))
    ground_truth = GroundTruth.from_dict(load_json(args.ground_truth))
    result = ChunkResult.from_dict(load_json(args.result))
    if manifest.sequence_id != result.sequence_id:
        raise SystemExit("manifest and result name different sequences")
    if manifest.coordinate_frame != result.coordinate_frame:
        raise SystemExit("manifest and result use different coordinate frames")
    if args.require_costs:
        result.costs.require_measured()

    summary = score_chunk_result(result, ground_truth)
    payload = {
        "sequence_id": result.sequence_id,
        "config_id": result.config_id,
        "split": manifest.split,
        "example_origin": manifest.example_origin,
        "measured_costs": result.costs.measured,
        "score": summary.to_dict(),
    }
    save_json(args.out, payload)
    epe = "none" if summary.epe is None else f"{summary.epe:.6f}"
    print(
        f"{result.config_id}: EPE {epe} m, "
        f"valid {summary.n_valid}, missing predictions {summary.n_missing_pred}"
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
