"""Occlusion definitions frozen before any new tracking score is opened.

Visibility is for choosing clips and for scoring. It is not a scheduler input.
The older bins in ``metrics.OCCLUSION_BINS`` stay on the historical scores.
The bins below are the redesign definition.

A reappearance is one valid-hidden to valid-visible transition on consecutive
frame ids. The historical ``n_reappearance_events`` field counts the eight
following samples, not these transitions. Post-reappearance error uses the
first eight frames starting at the transition, inclusive.

A longer candidate "includes" a reappearance only when that frame lies inside
the candidate window itself. The fixed-48 continuation does not count.
"""

from __future__ import annotations

from typing import Any

import numpy as np

OCCLUSION_CONTRACT_VERSION = "occlusion-v1"
REAPPEARANCE_WINDOW = 8
DURATION_BINS = ("0", "1-32", "33-64", "65-128", ">128")


def duration_bin(duration: int) -> str:
    if isinstance(duration, bool) or not isinstance(duration, (int, np.integer)) or int(duration) < 0:
        raise ValueError("occlusion duration must be a nonnegative integer")
    frames = int(duration)
    if frames <= 0:
        return "0"
    if frames <= 32:
        return "1-32"
    if frames <= 64:
        return "33-64"
    if frames <= 128:
        return "65-128"
    return ">128"


def unique_reappearances(
    frame_ids: list[int],
    visibility: np.ndarray,
    valid: np.ndarray,
) -> list[tuple[int, int]]:
    """Return ``(query_column, frame_id)`` for each hidden-to-visible transition."""

    frames = [int(frame) for frame in frame_ids]
    visible = np.asarray(visibility, dtype=bool)
    usable = np.asarray(valid, dtype=bool)
    if visible.shape != usable.shape or visible.shape[0] != len(frames):
        raise ValueError("visibility, valid, and frame ids must describe the same grid")
    events: list[tuple[int, int]] = []
    for column in range(visible.shape[1]):
        for index in range(1, len(frames)):
            previous = index - 1
            if frames[index] != frames[previous] + 1:
                continue
            if not usable[previous, column] or not usable[index, column]:
                continue
            if (not visible[previous, column]) and visible[index, column]:
                events.append((column, frames[index]))
    return events


def post_reappearance_frames(event_frame: int, window: int = REAPPEARANCE_WINDOW) -> list[int]:
    if window < 1:
        raise ValueError("the post-reappearance window must be at least one frame")
    start = int(event_frame)
    return list(range(start, start + int(window)))


def candidate_includes_reappearance(candidate_start: int, candidate_end: int, event_frame: int) -> bool:
    """True when the return falls inside the candidate, not its continuation."""

    return int(candidate_start) <= int(event_frame) <= int(candidate_end)


def rank_key(row: dict[str, Any]) -> tuple:
    """Sort key for the annotation-only clip ranking. Smaller is more occluded."""

    return (
        -float(row["median_occlusion_fraction"]),
        -float(row["median_longest_occlusion_frames"]),
        str(row["sequence_id"]),
    )
