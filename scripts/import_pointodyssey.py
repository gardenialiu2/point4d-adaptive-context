#!/usr/bin/env python3
"""Build a Part B manifest from one PointOdyssey annotations.npz or anno.npz."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.pointodyssey import write_manifest_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument("--scene-family", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--max-frames", type=int, default=200)
    args = parser.parse_args()
    destination = write_manifest_dir(
        args.annotation,
        args.out,
        args.sequence_id,
        args.scene_family,
        args.split,
        max_frames=args.max_frames,
    )
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
