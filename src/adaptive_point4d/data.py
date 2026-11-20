"""Sequence manifests and the synthetic example Part A can run against."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    COORDINATE_FRAME,
    GROUND_TRUTH_VERSION,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    LENGTHS,
    MANIFEST_VERSION,
    OVERLAP,
    RESULT_VERSION,
    ChunkResult,
    ChunkWindow,
    CostRecord,
    GroundTruth,
    PairedRecord,
    QuerySpec,
    SequenceManifest,
    assert_forward_progress,
    next_start,
    resolve_window,
    save_json,
)

SEQUENCE_ID = "box_reappear_v1"
SCENE_FAMILY_ID = "box_reappear"
LAST_FRAME = 103
PREVIOUS_END = 47
REAPPEARANCE_FRAME = 91
DRIFT_METERS = 0.4


def fixed_windows(last_frame: int, length: int, overlap: int = OVERLAP) -> list[ChunkWindow]:
    """Fixed schedule from frame 0 through ``last_frame``."""

    windows: list[ChunkWindow] = []
    start = 0
    previous_end = -1
    while True:
        end, span, terminal = resolve_window(start, length, last_frame)
        if previous_end >= 0:
            assert_forward_progress(previous_end, end)
        windows.append(ChunkWindow(start, end, span, "fixed", terminal))
        if terminal or end >= last_frame:
            return windows
        previous_end = end
        start = next_start(end, overlap)


def paired_windows(
    previous_end: int,
    length: int,
    last_frame: int,
    overlap: int = OVERLAP,
    continuation_length: int = 48,
) -> list[ChunkWindow]:
    """One 48 or 64 candidate, then fixed continuation until the clip ends."""

    start = next_start(previous_end, overlap)
    end, span, terminal = resolve_window(start, length, last_frame)
    assert_forward_progress(previous_end, end)
    windows = [ChunkWindow(start, end, span, "candidate", terminal)]
    cursor = end
    while cursor < last_frame:
        continuation_start = next_start(cursor, overlap)
        continuation_end, continuation_span, continuation_terminal = resolve_window(
            continuation_start, continuation_length, last_frame
        )
        assert_forward_progress(cursor, continuation_end)
        windows.append(
            ChunkWindow(
                continuation_start,
                continuation_end,
                continuation_span,
                "continuation",
                continuation_terminal,
            )
        )
        cursor = continuation_end
        if continuation_terminal:
            break
    return windows


def build_ground_truth() -> GroundTruth:
    frame_ids = list(range(LAST_FRAME + 1))
    trajectories = np.zeros((len(frame_ids), 2, 3), dtype=float)
    visibility = np.ones((len(frame_ids), 2), dtype=bool)
    for index, frame in enumerate(frame_ids):
        trajectories[index, 0] = (0.01 * frame, 0.0, 2.0)
        trajectories[index, 1] = (0.0, 0.01 * frame, 2.0)
        if 70 <= frame <= 90:
            visibility[index, 1] = False
    return GroundTruth(
        ground_truth_version=GROUND_TRUTH_VERSION,
        sequence_id=SEQUENCE_ID,
        coordinate_frame=COORDINATE_FRAME,
        frame_ids=frame_ids,
        query_ids=["p0", "p1"],
        trajectories=trajectories,
        visibility=visibility,
        valid=np.ones_like(visibility, dtype=bool),
    )


def build_manifest() -> SequenceManifest:
    return SequenceManifest(
        manifest_version=MANIFEST_VERSION,
        sequence_id=SEQUENCE_ID,
        scene_family_id=SCENE_FAMILY_ID,
        split="train",
        condition="reappearance_only_in_64",
        example_origin="synthetic_fixture",
        frame_ids=list(range(LAST_FRAME + 1)),
        sampling_stride=1,
        input_height=INPUT_HEIGHT,
        input_width=INPUT_WIDTH,
        queries=[
            QuerySpec("p0", (120.0, 80.0), "box"),
            QuerySpec("p1", (200.0, 90.0), "box"),
        ],
        annotation_path="ground_truth.json",
        coordinate_frame=COORDINATE_FRAME,
        overlap=OVERLAP,
        lengths=list(LENGTHS),
    )


def build_prediction(frame_ids: list[int], drift_after_reappearance: bool) -> tuple[np.ndarray, np.ndarray]:
    ground_truth = build_ground_truth()
    index = {frame: row for row, frame in enumerate(ground_truth.frame_ids)}
    trajectories = np.stack([ground_truth.trajectories[index[frame]] for frame in frame_ids])
    confidence = np.full((len(frame_ids), 2), 0.9, dtype=float)
    if drift_after_reappearance:
        for row, frame in enumerate(frame_ids):
            if frame >= REAPPEARANCE_FRAME:
                trajectories[row, 1, 0] += DRIFT_METERS
                confidence[row, :] = 0.25
    return trajectories, confidence


def build_branch(length: int, drift_after_reappearance: bool) -> ChunkResult:
    windows = paired_windows(PREVIOUS_END, length, LAST_FRAME)
    frame_ids = list(range(windows[0].start, windows[-1].end + 1))
    trajectories, confidence = build_prediction(frame_ids, drift_after_reappearance)
    candidate = windows[0]
    passes = len(windows)
    return ChunkResult(
        result_version=RESULT_VERSION,
        sequence_id=SEQUENCE_ID,
        state_id=f"branch-{length}",
        config_id=f"paired_{length}",
        length=candidate.length,
        overlap=OVERLAP,
        candidate_start=candidate.start,
        candidate_end=candidate.end,
        terminal=candidate.terminal,
        frame_ids=frame_ids,
        query_ids=["p0", "p1"],
        trajectories_global=trajectories,
        confidence=confidence,
        windows=windows,
        costs=CostRecord(
            runtime_s=None,
            flops=None,
            peak_memory_mb=None,
            n_passes=passes,
            measured=False,
            notes="Synthetic fixture. These pass counts are not Point4D measurements.",
        ),
        coordinate_frame=COORDINATE_FRAME,
        input_state_id="state-after-frame-47",
    )


def build_fixed_result(length: int, drift_after_reappearance: bool) -> ChunkResult:
    windows = fixed_windows(LAST_FRAME, length)
    frame_ids = list(range(windows[0].start, windows[-1].end + 1))
    trajectories, confidence = build_prediction(frame_ids, drift_after_reappearance)
    return ChunkResult(
        result_version=RESULT_VERSION,
        sequence_id=SEQUENCE_ID,
        state_id=f"fixed-{length}",
        config_id=f"fixed_{length}",
        length=length,
        overlap=OVERLAP,
        candidate_start=windows[0].start,
        candidate_end=windows[0].end,
        terminal=windows[-1].terminal,
        frame_ids=frame_ids,
        query_ids=["p0", "p1"],
        trajectories_global=trajectories,
        confidence=confidence,
        windows=windows,
        costs=CostRecord(
            runtime_s=None,
            flops=None,
            peak_memory_mb=None,
            n_passes=len(windows),
            measured=False,
            notes="Synthetic fixture. These pass counts are not Point4D measurements.",
        ),
        coordinate_frame=COORDINATE_FRAME,
        input_state_id="sequence-start",
    )


def build_paired_record(branch_48: ChunkResult, branch_64: ChunkResult) -> PairedRecord:
    scoring_frame_ids = list(range(40, LAST_FRAME + 1))
    return PairedRecord(
        paired_version="0.1",
        pair_id="box_reappear_boundary_47",
        sequence_id=SEQUENCE_ID,
        incoming_state_id="state-after-frame-47",
        scoring_frame_ids=scoring_frame_ids,
        query_ids=["p0", "p1"],
        endpoint_frame=LAST_FRAME,
        continuation_policy="fixed_48",
        branch_48=branch_48,
        branch_64=branch_64,
    )


def write_example(directory: Path | str) -> Path:
    """Write the shared fixture. Branch files are referenced by relative path."""

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    ground_truth = build_ground_truth()
    branch_48 = build_branch(48, drift_after_reappearance=True)
    branch_64 = build_branch(64, drift_after_reappearance=False)
    fixed_48 = build_fixed_result(48, drift_after_reappearance=True)
    fixed_64 = build_fixed_result(64, drift_after_reappearance=False)
    save_json(destination / "sequence_manifest.json", manifest.to_dict())
    save_json(destination / "ground_truth.json", ground_truth.to_dict())
    save_json(destination / "chunk_result_48.json", branch_48.to_dict())
    save_json(destination / "chunk_result_64.json", branch_64.to_dict())
    save_json(destination / "chunk_result_fixed_48.json", fixed_48.to_dict())
    save_json(destination / "chunk_result_fixed_64.json", fixed_64.to_dict())
    paired = {
        "paired_version": "0.1",
        "pair_id": "box_reappear_boundary_47",
        "sequence_id": SEQUENCE_ID,
        "incoming_state_id": "state-after-frame-47",
        "scoring_frame_ids": list(range(40, LAST_FRAME + 1)),
        "query_ids": ["p0", "p1"],
        "endpoint_frame": LAST_FRAME,
        "continuation_policy": "fixed_48",
        "branch_48": {"path": "chunk_result_48.json"},
        "branch_64": {"path": "chunk_result_64.json"},
    }
    save_json(destination / "paired_record.json", paired)
    return destination
