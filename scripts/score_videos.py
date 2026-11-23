#!/usr/bin/env python3
"""Score occlusion and motion for prepared clips. This is a CPU job.

It reads ``ground_truth.json`` files written by the PointOdyssey importer.
It does not load Point4D, a checkpoint, or a GPU. Pass files, a directory,
or both. A directory is searched for ``ground_truth.json``.

```bash
python scripts/score_videos.py \
  --ground-truth-dir data/prepared \
  --out outputs/video-scores.json
```
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import GroundTruth, load_json  # noqa: E402
from adaptive_point4d.video_scores import VideoScoreError, score_video  # noqa: E402


def _ground_truth_paths(files: list[Path], directories: list[Path]) -> list[Path]:
    paths = list(files)
    for directory in directories:
        paths.extend(sorted(directory.rglob("ground_truth.json")))
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    if not unique:
        raise VideoScoreError("no ground_truth.json files were found")
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, nargs="*", default=[])
    parser.add_argument("--ground-truth-dir", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        paths = _ground_truth_paths(args.ground_truth, args.ground_truth_dir)
        rows = [score_video(GroundTruth.from_dict(load_json(path))) for path in paths]
    except (VideoScoreError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": "cpu", "videos": rows}, indent=2) + "\n")
    for row in rows:
        print(
            f"{row['sequence_id']}: "
            f"occlusion {row['occlusion_fraction']:.3f} ({row['occlusion_bin']}) "
            f"motion {row['motion_m_per_frame']:.4f} m/frame ({row['motion_bin']})"
        )
    print(f"Wrote {len(rows)} videos to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
