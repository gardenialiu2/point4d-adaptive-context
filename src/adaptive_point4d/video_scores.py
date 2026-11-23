"""Per-video occlusion and motion scores for later scheduler analysis.

These scores describe the ground-truth clip. They are not model inputs. The
scheduler still sees only Point4D confidence. Scoring reads the prepared
tracks and visibility flags, so it runs on a CPU and does not load Point4D.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adaptive_point4d.contracts import GroundTruth

# Predeclared cuts, not fit to scheduler results.
# Motion is meters per frame. At 30 fps, 0.02 m/frame is 0.6 m/s.
OCCLUSION_EDGES = (0.05, 0.25)
MOTION_EDGES = (0.005, 0.02)


class VideoScoreError(ValueError):
    """A clip cannot be scored or joined to a scheduler result."""


def _bin(value: float, edges: tuple[float, float]) -> str:
    if value < edges[0]:
        return "low"
    if value < edges[1]:
        return "medium"
    return "high"


def occlusion_fraction(visibility: np.ndarray, valid: np.ndarray) -> float:
    """Mean, over points, of the fraction of valid frames that are hidden."""

    visible = np.asarray(visibility, dtype=bool)
    usable = np.asarray(valid, dtype=bool)
    if visible.shape != usable.shape or visible.ndim != 2:
        raise VideoScoreError("visibility and valid must share shape (frames, points)")
    counts = np.count_nonzero(usable, axis=0)
    keep = counts > 0
    if not np.any(keep):
        raise VideoScoreError("no point has a valid frame")
    hidden = np.count_nonzero(~visible & usable, axis=0)
    return float(np.mean(hidden[keep] / counts[keep]))


def motion_m_per_frame(trajectories: np.ndarray, valid: np.ndarray) -> float:
    """Mean step length, in meters, over valid-to-valid steps."""

    tracks = np.asarray(trajectories, dtype=float)
    usable = np.asarray(valid, dtype=bool)
    if tracks.ndim != 3 or tracks.shape[-1] != 3 or tracks.shape[:2] != usable.shape:
        raise VideoScoreError("trajectories must be (frames, points, 3) and match valid")
    if tracks.shape[0] < 2:
        raise VideoScoreError("motion needs at least two frames")
    steps = np.linalg.norm(np.diff(tracks, axis=0), axis=-1)
    keep = usable[1:] & usable[:-1] & np.isfinite(steps)
    counts = np.count_nonzero(keep, axis=0)
    moving = counts > 0
    if not np.any(moving):
        raise VideoScoreError("no valid step between consecutive frames")
    totals = np.sum(steps, axis=0, where=keep)
    return float(np.mean(totals[moving] / counts[moving]))


def hidden_run_lengths(visibility: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Length of every consecutive valid-but-hidden streak, across all points."""

    visible = np.asarray(visibility, dtype=bool)
    usable = np.asarray(valid, dtype=bool)
    if visible.shape != usable.shape or visible.ndim != 2:
        raise VideoScoreError("visibility and valid must share shape (frames, points)")
    hidden = (~visible) & usable
    padded = np.pad(hidden, ((1, 1), (0, 0)))
    changes = np.diff(padded.astype(np.int8), axis=0)
    starts = np.argwhere(changes == 1)
    ends = np.argwhere(changes == -1)
    if starts.size == 0:
        return np.zeros(0, dtype=np.int32)
    starts = starts[np.lexsort((starts[:, 0], starts[:, 1]))]
    ends = ends[np.lexsort((ends[:, 0], ends[:, 1]))]
    if starts.shape != ends.shape or not np.array_equal(starts[:, 1], ends[:, 1]):
        raise VideoScoreError("hidden-run pairing failed")
    return (ends[:, 0] - starts[:, 0]).astype(np.int32)


def longest_occlusion_frames(visibility: np.ndarray, valid: np.ndarray) -> int:
    lengths = hidden_run_lengths(visibility, valid)
    if lengths.size == 0:
        return 0
    return int(lengths.max())


def average_hidden_run_frames(visibility: np.ndarray, valid: np.ndarray) -> float:
    """Mean length of hidden runs. A clip with no hidden frame scores 0."""

    lengths = hidden_run_lengths(visibility, valid)
    if lengths.size == 0:
        return 0.0
    return float(np.mean(lengths))


def score_video(ground_truth: GroundTruth) -> dict[str, Any]:
    """Score one prepared clip. The result is an analysis record, not a feature."""

    hidden = occlusion_fraction(ground_truth.visibility, ground_truth.valid)
    motion = motion_m_per_frame(ground_truth.trajectories, ground_truth.valid)
    return {
        "sequence_id": ground_truth.sequence_id,
        "occlusion_fraction": hidden,
        "occlusion_bin": _bin(hidden, OCCLUSION_EDGES),
        "longest_occlusion_frames": longest_occlusion_frames(
            ground_truth.visibility, ground_truth.valid
        ),
        "average_hidden_run_frames": average_hidden_run_frames(
            ground_truth.visibility, ground_truth.valid
        ),
        "motion_m_per_frame": motion,
        "motion_bin": _bin(motion, MOTION_EDGES),
        "n_frames": int(len(ground_truth.frame_ids)),
        "n_points": int(len(ground_truth.query_ids)),
        "device": "cpu",
        "analysis_only": True,
        "model_input": False,
    }


def _benefit(row: dict[str, Any]) -> float:
    for key in ("sequence_id", "learned_epe", "fixed_64_epe"):
        if key not in row:
            raise VideoScoreError(f"result row is missing {key}")
    learned = float(row["learned_epe"])
    fixed = float(row["fixed_64_epe"])
    if not np.isfinite([learned, fixed]).all():
        raise VideoScoreError("errors must be finite")
    return fixed - learned


def summarize_scheduler_benefit(
    video_scores: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Mean accuracy gain of the learned choice over always-64, inside each bin.

    A positive benefit means the learned scheduler has lower 3D error than fixed 64.
    """

    by_sequence = {row["sequence_id"]: row for row in video_scores}
    grouped: dict[str, dict[str, list[float]]] = {"occlusion_bin": {}, "motion_bin": {}}
    missing = []
    for result in results:
        score = by_sequence.get(result["sequence_id"])
        if score is None:
            missing.append(result["sequence_id"])
            continue
        gain = _benefit(result)
        for axis in grouped:
            grouped[axis].setdefault(str(score[axis]), []).append(gain)
    summary = {
        axis: {
            name: {"n_videos": len(values), "mean_benefit_vs_fixed_64_m": float(np.mean(values))}
            for name, values in sorted(buckets.items())
        }
        for axis, buckets in grouped.items()
    }
    summary["missing_video_scores"] = missing
    summary["benefit_definition"] = "fixed_64_epe - learned_epe, in meters"
    return summary
