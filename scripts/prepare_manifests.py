#!/usr/bin/env python3
"""Write the synthetic manifest and chunk results Part A can score."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.data import write_example  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "fixtures" / "part_b",
        help="Directory for the manifest, ground truth, and chunk results.",
    )
    args = parser.parse_args()
    destination = write_example(args.out)
    print(f"Wrote the Part B fixture to {destination}")


if __name__ == "__main__":
    main()
