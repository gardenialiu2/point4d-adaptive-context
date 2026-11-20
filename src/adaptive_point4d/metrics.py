"""Point4D-style scores on one shared coordinate frame.

EPE is the mean 3D distance in meters. APD is the percentage of valid annotations
inside 0.1, 0.3, 0.5, and 1.0 meters. Survival is the fraction of the scored
interval before the first frame that exceeds a threshold. A missing prediction
on a valid annotation counts as a miss. It stays in the denominator.

One median scale is estimated for the whole scoring set and applied to every
frame. Windows are not aligned separately. Scale is median(||ground truth|| /
||prediction||) over finite predictions with nonzero length.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adaptive_point4d.contracts import (
    DISTANCE_THRESHOLDS_M,
    ChunkResult,
    GroundTruth,
    LabelRecord,
    PairedRecord,
)

REAPPEARANCE_WINDOW = 8
OCCLUSION_BINS = ("0", "1-8", "9-32", "33+")


@dataclass
class ScoreSummary:
    epe: float | None
    apd_percent: dict[str, float | None]
    survival: dict[str, float | None]
    survival_mean: float | None
    n_valid: int
    n_missing_pred: int
    scale: float
    scale_defined: bool
    per_query_epe: dict[str, float | None]
    difficult_point_epe: float | None
    post_reappearance_epe: float | None
    n_reappearance_events: int
    occlusion_bins: dict[str, dict[str, float | int | None]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "epe": self.epe,
            "apd_percent": self.apd_percent,
            "survival": self.survival,
            "survival_mean": self.survival_mean,
            "n_valid": self.n_valid,
            "n_missing_pred": self.n_missing_pred,
            "scale": self.scale,
            "scale_defined": self.scale_defined,
            "per_query_epe": self.per_query_epe,
            "difficult_point_epe": self.difficult_point_epe,
            "post_reappearance_epe": self.post_reappearance_epe,
            "n_reappearance_events": self.n_reappearance_events,
            "occlusion_bins": self.occlusion_bins,
        }


def sequence_scale(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, bool]:
    """One positive scale for every frame in this scoring set."""

    prediction_norm = np.linalg.norm(prediction, axis=-1)
    ground_truth_norm = np.linalg.norm(ground_truth, axis=-1)
    finite = np.isfinite(prediction).all(axis=-1) & np.isfinite(ground_truth).all(axis=-1)
    usable = valid & finite & (prediction_norm > 1e-8)
    if not np.any(usable):
        return 1.0, False
    ratios = ground_truth_norm[usable] / prediction_norm[usable]
    return float(np.median(ratios)), True


def score_prediction(
    prediction: np.ndarray,
    prediction_frames: list[int],
    ground_truth: GroundTruth,
    scoring_frame_ids: list[int],
    query_ids: list[str] | None = None,
    thresholds: tuple[float, ...] = DISTANCE_THRESHOLDS_M,
    reappearance_window: int = REAPPEARANCE_WINDOW,
) -> ScoreSummary:
    """Score ``prediction`` on ``scoring_frame_ids`` against ``ground_truth``."""

    if ground_truth.coordinate_frame != "frame0_camera":
        raise ValueError("ground truth must use the frame0_camera coordinate frame")
    selected_queries = list(query_ids or ground_truth.query_ids)
    aligned_prediction, prediction_present = _take_frames(
        prediction_frames, prediction, scoring_frame_ids, selected_queries, ground_truth.query_ids
    )
    aligned_truth, truth_present = _take_frames(
        ground_truth.frame_ids,
        ground_truth.trajectories,
        scoring_frame_ids,
        selected_queries,
        ground_truth.query_ids,
    )
    aligned_visibility, _ = _take_frames(
        ground_truth.frame_ids,
        ground_truth.visibility.astype(float),
        scoring_frame_ids,
        selected_queries,
        ground_truth.query_ids,
    )
    aligned_valid, _ = _take_frames(
        ground_truth.frame_ids,
        ground_truth.valid.astype(float),
        scoring_frame_ids,
        selected_queries,
        ground_truth.query_ids,
    )
    valid = truth_present & (aligned_valid > 0.5) & np.isfinite(aligned_truth).all(axis=-1)
    present = prediction_present & np.isfinite(aligned_prediction).all(axis=-1)
    scale, scale_defined = sequence_scale(aligned_prediction, aligned_truth, valid & present)
    scaled_prediction = aligned_prediction * scale
    distance = np.linalg.norm(scaled_prediction - aligned_truth, axis=-1)
    finite_error = valid & present & np.isfinite(distance)
    n_valid = int(valid.sum())
    n_missing = int((valid & ~present).sum())
    epe = float(distance[finite_error].mean()) if np.any(finite_error) else None

    apd: dict[str, float | None] = {}
    survival: dict[str, float | None] = {}
    for threshold in thresholds:
        key = _threshold_key(threshold)
        if n_valid == 0:
            apd[key] = None
            survival[key] = None
            continue
        within = finite_error & (distance < threshold)
        apd[key] = 100.0 * float(within.sum()) / n_valid
        survival[key] = _mean_survival(valid, finite_error, distance, threshold)
    survival_values = [value for value in survival.values() if value is not None]
    per_query = _per_query_epe(distance, finite_error, selected_queries)
    present_query_errors = [value for value in per_query.values() if value is not None]
    reappearance_frames = _reappearance_frame_ids(
        ground_truth, selected_queries, reappearance_window
    )
    reappearance_epe = _mean_on_frames(
        scoring_frame_ids, distance, finite_error, reappearance_frames, selected_queries
    )
    return ScoreSummary(
        epe=epe,
        apd_percent=apd,
        survival=survival,
        survival_mean=float(np.mean(survival_values)) if survival_values else None,
        n_valid=n_valid,
        n_missing_pred=n_missing,
        scale=scale,
        scale_defined=scale_defined,
        per_query_epe=per_query,
        difficult_point_epe=_difficult_point_epe(present_query_errors),
        post_reappearance_epe=reappearance_epe,
        n_reappearance_events=len(reappearance_frames),
        occlusion_bins=_occlusion_bins(ground_truth, per_query),
    )


def score_chunk_result(
    result: ChunkResult,
    ground_truth: GroundTruth,
    scoring_frame_ids: list[int] | None = None,
    query_ids: list[str] | None = None,
) -> ScoreSummary:
    if result.coordinate_frame != ground_truth.coordinate_frame:
        raise ValueError("prediction and ground truth use different coordinate frames")
    if result.sequence_id != ground_truth.sequence_id:
        raise ValueError("prediction and ground truth name different sequences")
    frames = scoring_frame_ids if scoring_frame_ids is not None else list(result.frame_ids)
    return score_prediction(
        result.trajectories_global,
        result.frame_ids,
        ground_truth,
        frames,
        query_ids or result.query_ids,
    )


def label_paired_record(
    paired: PairedRecord,
    ground_truth: GroundTruth,
    split: str,
) -> tuple[LabelRecord, ScoreSummary, ScoreSummary]:
    """Score both branches on the same frames. Benefit is error_48 - error_64."""

    if paired.sequence_id != ground_truth.sequence_id:
        raise ValueError("paired record and ground truth name different sequences")
    score_48 = score_chunk_result(
        paired.branch_48, ground_truth, paired.scoring_frame_ids, paired.query_ids
    )
    score_64 = score_chunk_result(
        paired.branch_64, ground_truth, paired.scoring_frame_ids, paired.query_ids
    )
    benefit = None
    if score_48.epe is not None and score_64.epe is not None:
        benefit = score_48.epe - score_64.epe
    return (
        LabelRecord(
            label_version="0.1",
            pair_id=paired.pair_id,
            sequence_id=paired.sequence_id,
            split=split,
            scoring_frame_ids=list(paired.scoring_frame_ids),
            query_ids=list(paired.query_ids),
            error_48=score_48.epe,
            error_64=score_64.epe,
            benefit=benefit,
            scale_48=score_48.scale,
            scale_64=score_64.scale,
            costs_48=paired.branch_48.costs,
            costs_64=paired.branch_64.costs,
            hindsight_choice=_hindsight(benefit),
        ),
        score_48,
        score_64,
    )


def _hindsight(benefit: float | None) -> str:
    if benefit is None:
        return "unknown"
    if benefit > 1e-8:
        return "64"
    if benefit < -1e-8:
        return "48"
    return "tie"


def _take_frames(
    source_frames: list[int],
    values: np.ndarray,
    wanted_frames: list[int],
    query_ids: list[str],
    source_query_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    source_index = {frame: row for row, frame in enumerate(source_frames)}
    query_index = {query_id: column for column, query_id in enumerate(source_query_ids)}
    missing_queries = [query_id for query_id in query_ids if query_id not in query_index]
    if missing_queries:
        raise ValueError(f"unknown query ids {missing_queries}")
    columns = [query_index[query_id] for query_id in query_ids]
    selected = np.asarray(values)[:, columns]
    rows = []
    present = []
    for frame in wanted_frames:
        if frame not in source_index:
            rows.append(np.full(selected.shape[1:], np.nan))
            present.append(False)
            continue
        rows.append(selected[source_index[frame]])
        present.append(True)
    stacked = np.stack(rows) if rows else np.zeros((0, len(query_ids), *selected.shape[2:]))
    frame_present = np.repeat(np.asarray(present)[:, None], len(query_ids), axis=1)
    return stacked, frame_present


def _per_query_epe(
    distance: np.ndarray,
    finite_error: np.ndarray,
    query_ids: list[str],
) -> dict[str, float | None]:
    scores: dict[str, float | None] = {}
    for column, query_id in enumerate(query_ids):
        mask = finite_error[:, column]
        scores[query_id] = float(distance[:, column][mask].mean()) if np.any(mask) else None
    return scores


def _difficult_point_epe(values: list[float]) -> float | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    cutoff = float(np.percentile(array, 75))
    difficult = array[array >= cutoff - 1e-12]
    return float(difficult.mean())


def _mean_survival(
    valid: np.ndarray,
    finite_error: np.ndarray,
    distance: np.ndarray,
    threshold: float,
) -> float | None:
    per_query = []
    for column in range(valid.shape[1]):
        considered = np.flatnonzero(valid[:, column])
        if considered.size == 0:
            continue
        survived = 0
        for row in considered:
            failed = (not finite_error[row, column]) or distance[row, column] > threshold
            if failed:
                break
            survived += 1
        per_query.append(survived / considered.size)
    if not per_query:
        return None
    return float(np.mean(per_query))


def _reappearance_frame_ids(
    ground_truth: GroundTruth,
    query_ids: list[str],
    window: int,
) -> list[tuple[str, int]]:
    events: list[tuple[str, int]] = []
    columns = {query_id: index for index, query_id in enumerate(ground_truth.query_ids)}
    frames = ground_truth.frame_ids
    for query_id in query_ids:
        column = columns[query_id]
        for index in range(1, len(frames)):
            previous = index - 1
            if frames[index] != frames[previous] + 1:
                continue
            if not ground_truth.valid[previous, column] or not ground_truth.valid[index, column]:
                continue
            became_visible = (
                not ground_truth.visibility[previous, column]
                and ground_truth.visibility[index, column]
            )
            if not became_visible:
                continue
            start = frames[index]
            events.extend((query_id, frame) for frame in range(start, start + window))
    return events


def _mean_on_frames(
    scoring_frame_ids: list[int],
    distance: np.ndarray,
    finite_error: np.ndarray,
    events: list[tuple[str, int]],
    query_ids: list[str],
) -> float | None:
    if not events:
        return None
    frame_row = {frame: row for row, frame in enumerate(scoring_frame_ids)}
    query_column = {query_id: column for column, query_id in enumerate(query_ids)}
    values = []
    for query_id, frame in events:
        row = frame_row.get(frame)
        column = query_column.get(query_id)
        if row is None or column is None or not finite_error[row, column]:
            continue
        values.append(float(distance[row, column]))
    if not values:
        return None
    return float(np.mean(values))


def _occlusion_bins(
    ground_truth: GroundTruth,
    per_query_epe: dict[str, float | None],
) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[float]] = {name: [] for name in OCCLUSION_BINS}
    columns = {query_id: index for index, query_id in enumerate(ground_truth.query_ids)}
    for query_id, error in per_query_epe.items():
        if error is None or query_id not in columns:
            continue
        duration = _longest_invisible_run(
            ground_truth.visibility[:, columns[query_id]],
            ground_truth.valid[:, columns[query_id]],
        )
        grouped[_bin_name(duration)].append(error)
    summary: dict[str, dict[str, float | int | None]] = {}
    for name, errors in grouped.items():
        summary[name] = {
            "n_queries": len(errors),
            "mean_epe": float(np.mean(errors)) if errors else None,
        }
    return summary


def _longest_invisible_run(visibility: np.ndarray, valid: np.ndarray) -> int:
    longest = 0
    current = 0
    for is_visible, is_valid in zip(visibility, valid, strict=True):
        if bool(is_valid) and not bool(is_visible):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _bin_name(duration: int) -> str:
    if duration <= 0:
        return "0"
    if duration <= 8:
        return "1-8"
    if duration <= 32:
        return "9-32"
    return "33+"


def _threshold_key(threshold: float) -> str:
    return f"{threshold:g}"
