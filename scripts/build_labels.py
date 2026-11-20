#!/usr/bin/env python3
"""Turn a paired 48-and-64 export into error_48, error_64, and benefit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    GroundTruth,
    SequenceManifest,
    load_json,
    load_paired_record,
    save_json,
)
from adaptive_point4d.metrics import label_paired_record  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = SequenceManifest.from_dict(load_json(args.manifest))
    ground_truth = GroundTruth.from_dict(load_json(args.ground_truth))
    paired = load_paired_record(args.paired)
    if manifest.sequence_id != paired.sequence_id:
        raise SystemExit("manifest and paired record name different sequences")

    label, score_48, score_64 = label_paired_record(paired, ground_truth, manifest.split)
    save_json(
        args.out,
        {
            "label": label.to_dict(),
            "diagnostics": {
                "note": "Diagnostics can use ground truth. Policies cannot.",
                "hindsight_is_diagnostic": True,
                "score_48": score_48.to_dict(),
                "score_64": score_64.to_dict(),
            },
        },
    )
    benefit = "none" if label.benefit is None else f"{label.benefit:.6f}"
    print(
        f"{label.pair_id}: error_48 {label.error_48}, error_64 {label.error_64}, "
        f"benefit {benefit}, hindsight {label.hindsight_choice} (diagnostic only)"
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
