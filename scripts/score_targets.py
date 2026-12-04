#!/usr/bin/env python3
"""Print the frozen scoring windows, or check them against a saved audit.

This command does not run Point4D. Pass a completed-through frame and an
endpoint to see the delayed and all-new intervals. ``--check-golden`` locks
the missing-prediction rule. ``--audit`` checks a saved score audit against
the same window math.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.scoring_targets import golden_example, scoring_windows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-through", type=int)
    parser.add_argument("--endpoint", type=int)
    parser.add_argument("--check-golden", action="store_true")
    parser.add_argument("--audit", type=Path, help="score_audit.json from a paired rescore")
    args = parser.parse_args()
    report = {}
    if args.check_golden:
        report["golden"] = golden_example()
    if args.completed_through is not None or args.endpoint is not None:
        if args.completed_through is None or args.endpoint is None:
            raise SystemExit("pass both --completed-through and --endpoint")
        report["windows"] = scoring_windows(args.completed_through, args.endpoint)
    if args.audit is not None:
        mismatches = _check_audit(args.audit)
        report["audit"] = {"path": str(args.audit), "mismatches": mismatches}
        if mismatches:
            print(json.dumps(report, indent=2))
            return 1
    if not report:
        raise SystemExit("pass --check-golden, --audit, or both frame arguments")
    print(json.dumps(report, indent=2))
    return 0


def _check_audit(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    mismatches = []
    for row in rows:
        targets = row["targets"]
        old = targets["old_scoring_interval_inclusive"]
        new = targets["new_scoring_interval_inclusive"]
        windows = scoring_windows(new[0] - 1, new[1])
        expected_new = [windows["all_new"]["start"], windows["all_new"]["end"]]
        expected_old = [windows["delayed"]["start"], windows["delayed"]["end"]]
        if list(new) != expected_new or list(old) != expected_old:
            mismatches.append(
                {
                    "sequence_id": row["sequence_id"],
                    "boundary_index": row["boundary_index"],
                    "saved_new": list(new),
                    "saved_old": list(old),
                    "expected_new": expected_new,
                    "expected_old": expected_old,
                }
            )
    return mismatches


if __name__ == "__main__":
    raise SystemExit(main())
