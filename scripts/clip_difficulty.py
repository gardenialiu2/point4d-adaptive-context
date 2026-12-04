#!/usr/bin/env python3
"""C4: occlusion and motion of the scored points, joined with test errors.

Reads the same prepared ground_truth.json the scorer reads: the 32 scored
queries over the scored frames (the first 1,000 on the test run). This is
offline analysis. Visibility and trajectories here never reach a policy.

    python scripts/clip_difficulty.py \
        --prepared results/diagnostics-2026-12-01/prepared \
        --results results/test-13-1000-2026-11-30/summary.json \
                  results/test-13-1000-fixed64-2026-11-30/summary.json \
        --out results/diagnostics-2026-12-01/clip_difficulty.json

Per clip:
- hidden_fraction: share of valid (query, frame) entries that are not visible
- hidden runs: consecutive valid-but-hidden frames for one query; an invalid
  frame ends a run
- longest_hidden_run_median: median over queries of each query's longest run
- runs_within_40: share of runs no longer than 40 frames, the new frames of a
  48-frame chunk after 8 overlap
- runs_beyond_120: share of runs longer than 120, the new frames of a 128 chunk
- speed: per-query median 3D step between consecutive valid frames, in the
  ground-truth coordinate frame (meters per frame); median and 90th percentile
  over queries
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXCLUDED_FROM_MEANS = ("ani2",)


def runs(mask: np.ndarray, valid: np.ndarray) -> list[int]:
    """Lengths of consecutive True entries in mask, broken by invalid frames."""

    lengths = []
    current = 0
    for hidden, ok in zip(mask, valid):
        if ok and hidden:
            current += 1
        else:
            if current:
                lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def clip_stats(ground_truth: dict) -> dict:
    traj = np.asarray(ground_truth["trajectories"], dtype=float)
    visible = np.asarray(ground_truth["visibility"], dtype=bool)
    valid = np.asarray(ground_truth["valid"], dtype=bool) & np.isfinite(traj).all(axis=-1)
    frames, queries = visible.shape
    hidden = valid & ~visible
    all_runs: list[int] = []
    longest = []
    speeds = []
    for query in range(queries):
        query_runs = runs(hidden[:, query], valid[:, query])
        all_runs.extend(query_runs)
        longest.append(max(query_runs) if query_runs else 0)
        both = valid[1:, query] & valid[:-1, query]
        if both.any():
            steps = np.linalg.norm(np.diff(traj[:, query], axis=0), axis=-1)[both]
            speeds.append(float(np.median(steps)))
    run_array = np.asarray(all_runs, dtype=float)
    return {
        "frames": int(frames),
        "queries": int(queries),
        "valid_fraction": float(valid.mean()),
        "hidden_fraction": float(hidden.sum() / max(valid.sum(), 1)),
        "queries_ever_hidden": int(sum(length > 0 for length in longest)),
        "hidden_runs": int(len(all_runs)),
        "hidden_run_median": float(np.median(run_array)) if len(run_array) else 0.0,
        "longest_hidden_run_median": float(np.median(longest)),
        "runs_within_40": float(np.mean(run_array <= 40)) if len(run_array) else None,
        "runs_beyond_120": float(np.mean(run_array > 120)) if len(run_array) else None,
        "speed_median_m_per_frame": float(np.median(speeds)) if speeds else None,
        "speed_p90_m_per_frame": float(np.percentile(speeds, 90)) if speeds else None,
        "coordinate_frame": ground_truth.get("coordinate_frame"),
    }


def find_ground_truth(roots: list[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in roots:
        for path in sorted(root.rglob("ground_truth.json")):
            clip = json.loads(path.read_text()).get("sequence_id") or path.parent.name
            found.setdefault(clip, path)
    return found


def load_errors(paths: list[Path]) -> dict[str, dict[str, float]]:
    errors: dict[str, dict[str, float]] = {}
    for path in paths:
        for row in json.loads(path.read_text()).get("rows", []):
            if row.get("error_epe_m") is not None:
                errors.setdefault(row["sequence_id"], {})[row["policy"]] = float(row["error_epe_m"])
    return errors


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, nargs="+", required=True,
                        help="folders searched recursively for ground_truth.json")
    parser.add_argument("--results", type=Path, nargs="*", default=[],
                        help="summary.json files whose rows give error per clip and policy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    truth_paths = find_ground_truth(args.prepared)
    if not truth_paths:
        raise SystemExit("no ground_truth.json found")
    errors = load_errors(args.results)
    clips = {}
    for clip, path in sorted(truth_paths.items()):
        stats = clip_stats(json.loads(path.read_text()))
        stats["ground_truth_path"] = str(path)
        stats["errors_m"] = errors.get(clip, {})
        base48 = stats["errors_m"].get("fixed_48")
        stats["gain_vs_48_m"] = {
            policy: value - base48 for policy, value in stats["errors_m"].items() if base48 is not None and policy != "fixed_48"
        }
        clips[clip] = stats

    correlations = {}
    metrics = ("hidden_fraction", "longest_hidden_run_median", "runs_within_40", "speed_median_m_per_frame")
    policies = sorted({policy for stats in clips.values() for policy in stats["gain_vs_48_m"]})
    for policy in policies:
        for metric in metrics:
            pairs = [
                (stats[metric], stats["gain_vs_48_m"][policy])
                for clip, stats in clips.items()
                if clip not in EXCLUDED_FROM_MEANS and stats.get(metric) is not None and policy in stats["gain_vs_48_m"]
            ]
            if pairs:
                correlations[f"{policy}_gain_vs_{metric}"] = {
                    "spearman": spearman([a for a, _ in pairs], [b for _, b in pairs]),
                    "n_clips": len(pairs),
                }
    payload = {
        "note": "Offline analysis of scored points. Gains are policy error minus fixed 48 error; negative is better. "
                "Correlations exclude ani2 and use few clips; treat them as descriptive.",
        "excluded_from_correlations": list(EXCLUDED_FROM_MEANS),
        "clips": clips,
        "spearman": correlations,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    header = f"{'clip':26} {'hidden':>6} {'longest':>7} {'<=40':>5} {'>120':>5} {'speed':>7}  gains vs 48 (cm)"
    print(header)
    for clip, stats in clips.items():
        gains = "  ".join(f"{policy} {100 * value:+.1f}" for policy, value in sorted(stats["gain_vs_48_m"].items()))
        speed = stats["speed_median_m_per_frame"]
        within = stats["runs_within_40"]
        beyond = stats["runs_beyond_120"]
        print(f"{clip:26} {stats['hidden_fraction']:6.2f} {stats['longest_hidden_run_median']:7.0f} "
              f"{(within if within is not None else float('nan')):5.2f} {(beyond if beyond is not None else float('nan')):5.2f} "
              f"{(speed if speed is not None else float('nan')):7.4f}  {gains}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
