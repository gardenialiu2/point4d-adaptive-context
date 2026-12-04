"""Frozen scoring windows for the scheduler redesign.

Two targets share one scorer. The delayed window starts after the longest
candidate has finished, which is what the saved labels used. The all-new
window starts on the first frame after the decision. Neither window is a
claim that retraining improves a deployed scheduler.

Rules locked here:

- One median scale per candidate per window, re-estimated on that window.
  Holding the delayed-window scale fixed is a diagnostic, not a third target.
- A valid annotation with a missing or non-finite prediction stays in the
  APD denominator and is counted in ``n_missing_pred``. EPE averages the
  finite distances only. A window with no finite distance has ``epe is None``
  and is unscorable.
- Overlap is not scored twice. The branch track is already stitched by global
  frame id, and the scorer reads each frame once.
- The endpoint is inclusive and is the last annotated frame, unless a caller
  passes an earlier declared endpoint.
- A paired old/new comparison keeps only rows whose six lengths are finite
  on both windows. The two ``ani18_new_f`` attempts that have no delayed
  labels stay out of that pair.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adaptive_point4d.contracts import GroundTruth
from adaptive_point4d.metrics import score_prediction

SCORING_TARGET_VERSION = "scoring-target-v1"
OVERLAP = 8
LONGEST_CANDIDATE = 128


def scoring_windows(
    completed_through: int,
    endpoint: int,
    *,
    overlap: int = OVERLAP,
    longest: int = LONGEST_CANDIDATE,
) -> dict[str, dict[str, int | bool]]:
    """Return the inclusive delayed and all-new intervals.

    ``completed_through`` is the last frame of the chunk the decision is
    allowed to see. ``endpoint`` is the last frame that may be scored.
    """

    completed = int(completed_through)
    end = int(endpoint)
    if completed < -1 or end < 0:
        raise ValueError("frame indices must be integers, and the endpoint must be nonnegative")
    all_new_start = completed + 1
    delayed_start = all_new_start + (int(longest) - int(overlap))
    return {
        "all_new": _interval("all_new", all_new_start, end),
        "delayed": _interval("delayed", delayed_start, end),
    }


def frame_ids(window: dict[str, int | bool]) -> list[int]:
    start = int(window["start"])
    end = int(window["end"])
    if start > end:
        return []
    return list(range(start, end + 1))


def score_window(
    prediction: np.ndarray,
    prediction_frames: list[int],
    ground_truth: GroundTruth,
    window: dict[str, int | bool],
    query_ids: list[str] | None = None,
) -> Any:
    """Score one candidate on one frozen window. Returns the existing summary."""

    frames = frame_ids(window)
    if not frames:
        raise ValueError(f"{window['name']} has no frames at or before the endpoint")
    return score_prediction(
        prediction,
        prediction_frames,
        ground_truth,
        frames,
        query_ids,
    )


def _interval(name: str, start: int, end: int) -> dict[str, int | bool]:
    return {
        "name": name,
        "start": int(start),
        "end": int(end),
        "scorable": int(start) <= int(end),
        "n_frames": max(0, int(end) - int(start) + 1),
    }


def golden_example() -> dict[str, Any]:
    """Small constructed case that locks the window math and the missing-prediction rule."""

    windows = scoring_windows(167, 999)
    ground_truth = GroundTruth(
        ground_truth_version="0.1",
        sequence_id="golden",
        coordinate_frame="frame0_camera",
        frame_ids=[0, 1, 2, 3],
        query_ids=["p0"],
        trajectories=np.array([[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]]),
        visibility=np.ones((4, 1), dtype=bool),
        valid=np.ones((4, 1), dtype=bool),
    )
    prediction = np.array([[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]], [[np.nan, np.nan, np.nan]], [[0.0, 0.0, 1.0]]])
    window = {"name": "all_new", "start": 0, "end": 3, "scorable": True, "n_frames": 4}
    summary = score_window(prediction, [0, 1, 2, 3], ground_truth, window, ["p0"])
    return {
        "scoring_target_version": SCORING_TARGET_VERSION,
        "pilot_boundary": {
            "completed_through": 167,
            "endpoint": 999,
            "all_new": [windows["all_new"]["start"], windows["all_new"]["end"]],
            "delayed": [windows["delayed"]["start"], windows["delayed"]["end"]],
        },
        "missing_prediction": {
            "epe": summary.epe,
            "n_valid": summary.n_valid,
            "n_missing_pred": summary.n_missing_pred,
            "apd_0.1": summary.apd_percent["0.1"],
            "scale": summary.scale,
        },
    }
