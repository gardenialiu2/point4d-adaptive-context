"""Six-feature contract for collection and for the live scheduler.

The six numbers are the only inputs. Ground truth is not one of them.
Preprocessing mean and scale are fit inside each model on its training rows
only. This module does not fit them.

History is the last two finished chunks, oldest first. A missing older slot
is a zero block whose presence flag is 0. A present slot's presence flag is
1, and its executed length is divided by 128. That flag is how a missing
chunk is told apart from a measured zero.

Speed, confidence drop, and overlap on a chunk that did run must be measured.
They are not filled with zero. Overlap uses at most the last eight shared
frames with the chunk before it. If that predecessor does not exist, overlap
is absent and a strict row is refused.
"""

from __future__ import annotations

from typing import Any

from adaptive_point4d.contracts import ChunkResult
from adaptive_point4d.features import extract_confidence_features, track_summaries
from adaptive_point4d.scheduler import CURRENT_FEATURES, HISTORY_CHUNKS, LENGTHS, SchedulerError

FEATURE_CONTRACT_VERSION = "six-feature-v1"
LOW_CONFIDENCE_THRESHOLD = 0.5
LOWER_QUANTILE = 0.25

FEATURE_UNITS = {
    "confidence_median": "median of finite confidences on the finished chunk",
    "confidence_lower_quantile": "0.25 quantile of those same confidences",
    "low_confidence_fraction": "fraction of those confidences below 0.5",
    "median_speed_m": "median across points of mean step length, meters per frame",
    "confidence_drop": "median confidence on the first frame minus median on the last frame",
    "overlap_disagreement_m": "median over up to 8 shared frames of mean point distance, meters",
}


class FeatureContractError(ValueError):
    """A decision row does not match the six-feature contract."""


def validate_chunk(chunk: dict[str, Any], *, where: str, require_length: bool = False) -> None:
    """Require six finite features. History chunks also need the executed length."""

    for name in CURRENT_FEATURES:
        value = chunk.get(name)
        if value is None:
            raise FeatureContractError(f"{where} is missing measured {name}")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise FeatureContractError(f"{where} has a non-numeric {name}") from exc
        if number != number or number in {float("inf"), float("-inf")}:
            raise FeatureContractError(f"{where} has a non-finite {name}")
    if require_length or "chosen_length" in chunk:
        if "chosen_length" not in chunk:
            raise FeatureContractError(f"{where} is missing chosen_length")
        length = int(chunk["chosen_length"])
        if length not in LENGTHS:
            raise FeatureContractError(f"{where} chosen_length must be one of {LENGTHS}")


def validate_row(row: dict[str, Any]) -> None:
    """Require the current six features and the same six on every history chunk."""

    validate_chunk(row, where="current chunk")
    chunks = list(row.get("previous_chunks") or [])
    if len(chunks) > HISTORY_CHUNKS:
        chunks = chunks[-HISTORY_CHUNKS:]
    starts = []
    for index, chunk in enumerate(chunks):
        validate_chunk(chunk, where=f"previous_chunks[{index}]", require_length=True)
        source = chunk.get("source") or {}
        if "source_start" in source:
            starts.append(int(source["source_start"]))
    if starts != sorted(starts):
        raise FeatureContractError("previous_chunks must be oldest first")


def validate_table(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows):
        try:
            validate_row(row)
        except FeatureContractError as exc:
            raise FeatureContractError(f"row {index}: {exc}") from exc
        except SchedulerError as exc:
            raise FeatureContractError(f"row {index}: {exc}") from exc


def extract_decision_row(
    result: ChunkResult,
    *,
    previous_tracks: tuple | None = None,
    previous_chunks: list[dict] | None = None,
    low_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    lower_quantile: float = LOWER_QUANTILE,
) -> dict[str, Any]:
    """Build one strict decision row from the chunk that just finished.

    ``previous_tracks`` is ``(frame_ids, trajectory)`` for the chunk before
    this one, used only for overlap. ``previous_chunks`` is the history the
    model reads, oldest first, and must already contain measured features.
    """

    features = extract_confidence_features(
        result,
        "previous_accepted",
        low_threshold=low_threshold,
        lower_quantile=lower_quantile,
    )
    motion = track_summaries(
        result.trajectories_global,
        result.confidence,
        result.frame_ids,
        previous_tracks,
        missing_as_none=True,
    )
    row = {
        "confidence_median": features.confidence_median,
        "confidence_lower_quantile": features.confidence_lower_quantile,
        "low_confidence_fraction": features.low_confidence_fraction,
        "median_speed_m": motion["median_speed_m"],
        "confidence_drop": motion["confidence_drop"],
        "overlap_disagreement_m": motion["overlap_disagreement_m"],
        "previous_chunks": list(previous_chunks or [])[-HISTORY_CHUNKS:],
        "feature_contract": FEATURE_CONTRACT_VERSION,
    }
    validate_row(row)
    return row
