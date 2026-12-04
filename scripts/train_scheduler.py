#!/usr/bin/env python3
"""Fit the four chunk-length schedulers on a CPU.

The input is a JSON object with a ``rows`` list. Each row has the confidence
summaries from a finished Point4D chunk, the measured 3D error of the 32, 48,
64, 80, 96, and 128 candidates, and optionally the two previous chunks. Example::

    python scripts/train_scheduler.py \\
        --rows data/scheduler/rows.json \\
        --out outputs/scheduler \\
        --lambda 0.01

Omit ``--lambda`` only when the file contains validation rows. The smallest
grid value whose validation labels use more than one length is then frozen.
Test rows are rejected. Training does not use a GPU.

Write ``"measured": true`` in the JSON only when the errors come from Point4D.
A table whose labels are all the same length is refused unless
``--allow-constant-label`` is set, and that fit is marked measured false.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.scheduler import (  # noqa: E402
    SchedulerError,
    save_schedulers,
    train_payload,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--lambda",
        dest="penalty",
        type=float,
        default=None,
        help="Frozen meters-per-GiB penalty. Chosen on validation when omitted.",
    )
    parser.add_argument("--allow-constant-label", action="store_true")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tree-depth", type=int, default=3, help="Depth of the history decision tree.")
    args = parser.parse_args()
    payload = json.loads(args.rows.read_text())
    try:
        trained = train_payload(
            payload,
            penalty=args.penalty,
            allow_constant_label=args.allow_constant_label,
            hidden=args.hidden,
            steps=args.steps,
            learning_rate=args.learning_rate,
            seed=args.seed,
            tree_depth=args.tree_depth,
        )
    except SchedulerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    save_schedulers(trained, args.out)
    for availability, saved in trained.items():
        print(
            f"{availability}: gate {saved['evidence_gate']}, "
            f"lambda {saved['lambda_m_per_gib']}, "
            f"selected {saved['selected_model']}, "
            f"measured {saved['measured']}, device cpu"
        )
        print(f"Wrote {args.out / availability / 'scheduler.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
