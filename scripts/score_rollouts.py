#!/usr/bin/env python3
"""Score a folder index of finished policy rollouts.

The index lists each policy, video, and repeat. This script writes the error,
runtime, memory, and failure table. It does not train a scheduler and it does
not choose which setting wins. A missing learned rollout stays missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.rollout_scores import save_summary, score_rollouts, write_error_runtime_plot  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="JSON list of finished rollouts")
    parser.add_argument("--out", type=Path, required=True, help="Comparison JSON to write")
    parser.add_argument("--plot", type=Path, help="Optional SVG of mean error against total median runtime")
    args = parser.parse_args(argv)
    index = json.loads(args.index.read_text())
    summary = score_rollouts(index, args.index.parent)
    save_summary(summary, args.out)
    if args.plot is not None:
        write_error_runtime_plot(summary, args.plot)
        print(f"Wrote {args.plot}")
    learned = summary["policies"].get("learned_direct")
    learned_epe = None if learned is None else learned["mean_epe_m"]
    print(json.dumps({
        "split": summary["split"],
        "policies": sorted(summary["policies"]),
        "learned_direct_mean_epe_m": learned_epe,
        "selects_policy": summary["selects_policy"],
    }, indent=2))


if __name__ == "__main__":
    main()
