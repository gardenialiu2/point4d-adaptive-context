#!/usr/bin/env python3
"""Rank PointOdyssey clips by occlusion in the annotations.

A frame is occluded when the annotation marks the point valid and not visible.
The rank uses the median of those fractions across points. Visibility is a
dataset score for choosing clips. It is not a scheduler input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.pointodyssey import longest_occlusion  # noqa: E402


def _flag(archive, names, shape):
    for name in names:
        if name not in archive.files:
            continue
        values = np.asarray(archive[name])
        if values.shape != shape:
            raise ValueError(f"{name} shape {values.shape} != {shape}")
        return values.astype(bool)
    raise ValueError(f"annotation is missing {' or '.join(names)}")


def score_visibility(visible: np.ndarray, valid: np.ndarray, min_valid: int = 8) -> dict | None:
    """Score one clip. Points with fewer than min_valid frames are left out."""

    if visible.shape != valid.shape or visible.ndim != 2:
        raise ValueError("visibility and valid must be (frames, points)")
    fractions = []
    longest_runs = []
    for column in range(valid.shape[1]):
        usable = int(valid[:, column].sum())
        if usable < min_valid:
            continue
        occluded = valid[:, column] & ~visible[:, column]
        fractions.append(float(occluded.sum()) / usable)
        longest_runs.append(longest_occlusion(visible[:, column], valid[:, column]))
    if not fractions:
        return None
    fraction_array = np.asarray(fractions)
    run_array = np.asarray(longest_runs)
    return {
        "n_frames": int(visible.shape[0]),
        "n_points": int(len(fractions)),
        "median_occlusion_fraction": float(np.median(fraction_array)),
        "mean_occlusion_fraction": float(fraction_array.mean()),
        "median_longest_occlusion_frames": float(np.median(run_array)),
        "max_longest_occlusion_frames": int(run_array.max()),
    }


def score_annotation(path: Path, min_valid: int = 8) -> dict | None:
    with np.load(path, allow_pickle=False) as archive:
        if "trajs_3d" not in archive.files:
            raise ValueError(f"{path} has no trajs_3d")
        frames, points = np.asarray(archive["trajs_3d"]).shape[:2]
        visible = _flag(archive, ("visibilities", "visibs"), (frames, points))
        valid = _flag(archive, ("valids", "valid"), (frames, points))
    scored = score_visibility(visible, valid, min_valid)
    if scored is None:
        return None
    scored["sequence_id"] = path.parent.name
    scored["annotation"] = str(path)
    return scored


def rank_clips(rows: list[dict]) -> list[dict]:
    return sorted(
        rows,
        key=lambda row: (
            -row["median_occlusion_fraction"],
            -row["median_longest_occlusion_frames"],
            row["sequence_id"],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory that contains anno.npz clips")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--min-valid", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(args.root.rglob("anno.npz"))
    if not paths:
        raise SystemExit(f"no anno.npz files under {args.root}")
    rows = []
    for path in paths:
        scored = score_annotation(path, args.min_valid)
        if scored is not None:
            rows.append(scored)
    ranked = rank_clips(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"clips": ranked}, indent=2) + "\n")
    print(f"{len(ranked)} clips scored, wrote {args.out}")
    for index, row in enumerate(ranked[: args.top], start=1):
        print(
            f"{index:2} {row['sequence_id']:28} "
            f"median_occluded={row['median_occlusion_fraction']:.3f} "
            f"median_run={row['median_longest_occlusion_frames']:.0f} "
            f"max_run={row['max_longest_occlusion_frames']} "
            f"points={row['n_points']}"
        )


if __name__ == "__main__":
    main()
