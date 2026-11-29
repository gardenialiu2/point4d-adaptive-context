"""Confidence features available at a decision, without ground truth."""

from __future__ import annotations

import numpy as np

from adaptive_point4d.contracts import (
    FEATURE_VERSION,
    AVAILABILITY,
    ChunkResult,
    FeatureRecord,
    reject_feature_keys,
)


def track_summaries(traj, confidence, frame_ids, previous=None, *, missing_as_none: bool = False) -> dict[str, float | None]:
    """Speed, confidence drop, and overlap disagreement from one finished chunk.

    These match the summaries used to fit the saved scheduler. ``previous`` is
    ``(frame_ids, traj)`` for the chunk before this one. Ground truth is not read.

    The default fills an undefined summary with 0 so older saved models keep the
    vector they were fit on. ``missing_as_none=True`` leaves that summary as
    None instead of writing a measured zero.
    """

    undefined = None if missing_as_none else 0.0
    traj = np.asarray(traj, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    frame_ids = np.asarray(frame_ids)
    finite = np.isfinite(traj).all(axis=-1)
    step = np.linalg.norm(np.diff(traj, axis=0), axis=-1)
    usable = finite[1:] & finite[:-1]
    speeds = [
        float(step[usable[:, point], point].mean())
        for point in range(traj.shape[1])
        if usable[:, point].any()
    ]
    median_speed = float(np.median(speeds)) if speeds else undefined
    start = confidence[0][np.isfinite(confidence[0])]
    end = confidence[-1][np.isfinite(confidence[-1])]
    drop = float(np.median(start) - np.median(end)) if start.size and end.size else undefined
    overlap = undefined
    if previous is not None:
        prev_frames, prev_traj = previous
        index = {int(frame): i for i, frame in enumerate(frame_ids)}
        prev_index = {int(frame): i for i, frame in enumerate(np.asarray(prev_frames))}
        common = [frame for frame in index if frame in prev_index][-8:]
        distances = []
        for frame in common:
            current = traj[index[frame]]
            earlier = np.asarray(prev_traj)[prev_index[frame]]
            ok = np.isfinite(current).all(axis=-1) & np.isfinite(earlier).all(axis=-1)
            if ok.any():
                distances.append(float(np.linalg.norm(current[ok] - earlier[ok], axis=-1).mean()))
        if distances:
            overlap = float(np.median(distances))
    return {
        "median_speed_m": median_speed,
        "confidence_drop": drop,
        "overlap_disagreement_m": overlap,
    }


def extract_confidence_features(
    result: ChunkResult,
    availability: str,
    low_threshold: float = 0.5,
    lower_quantile: float = 0.25,
) -> FeatureRecord:
    """Summarize confidence from frames that have already been run.

    A candidate window contributes only its own frames. Continuation frames are
    excluded so a later rerun cannot leak into the decision that would request it.
    A fixed schedule has no candidate window, so every exported frame is used.
    """

    if availability not in AVAILABILITY:
        raise ValueError(f"availability must be one of {AVAILABILITY}")
    if availability == "standard_pass" and result.length != 48:
        raise ValueError("the standard pass is the 48-frame candidate")
    reject_feature_keys(result.optional_signals)
    confidence = _decision_confidence(result)
    finite = confidence[np.isfinite(confidence)]
    missing = finite.size == 0
    per_query = []
    for column in range(confidence.shape[1]):
        column_values = confidence[:, column]
        column_values = column_values[np.isfinite(column_values)]
        per_query.append(None if column_values.size == 0 else float(np.median(column_values)))
    return FeatureRecord(
        feature_version=FEATURE_VERSION,
        sequence_id=result.sequence_id,
        state_id=result.state_id,
        availability=availability,
        query_ids=list(result.query_ids),
        confidence_median=None if missing else float(np.median(finite)),
        confidence_lower_quantile=None if missing else float(np.quantile(finite, lower_quantile)),
        low_confidence_fraction=None if missing else float(np.mean(finite < low_threshold)),
        per_query_confidence_median=per_query,
        missing=missing,
    )


def _decision_confidence(result: ChunkResult) -> np.ndarray:
    candidates = [window for window in result.windows if window.role == "candidate"]
    if not candidates:
        return np.asarray(result.confidence, dtype=float)
    window = candidates[0]
    rows = [
        row
        for row, frame in enumerate(result.frame_ids)
        if window.start <= frame <= window.end
    ]
    return np.asarray(result.confidence, dtype=float)[rows]
