"""Turn PointOdyssey annotation files into Part B manifests.

PointOdyssey already stores 3D tracks and visibility. This module counts hidden
frames. It does not hand-label points. A sequence is tagged from its longest
occlusion:

- 0 hidden frames: no occlusion
- 1 to 39: short enough that a 48-frame chunk can still move past it
- 40 to 64: long enough that a 64-frame chunk may be the first to see the return
- 65 or more: longer than both candidate chunks

Those tags describe the clip. They do not know where a chunk boundary will fall.
"""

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
    GroundTruth,
    QuerySpec,
    SequenceManifest,
    save_json,
)

MAX_POINTS = 32
SHORT_OCCLUSION_MAX = 39
LONGER_CHUNK_MAX = 64


def load_annotation(
    path: Path | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return trajectories (T, N, 3), visibility, valid, and optional pixels (T, N, 2)."""

    archive = np.load(path, allow_pickle=True)
    names = set(archive.files)
    if "trajs_3d" not in names:
        raise ValueError(f"{path} has no trajs_3d. Found {sorted(names)}")
    trajectories = np.asarray(archive["trajs_3d"], dtype=float)
    if trajectories.ndim != 3 or trajectories.shape[-1] != 3:
        raise ValueError(f"trajs_3d shape {trajectories.shape} is not (T, N, 3)")
    visibility = _flag_array(archive, ("visibilities", "visibs"), trajectories.shape[:2])
    valid = _flag_array(archive, ("valids", "valid"), trajectories.shape[:2], default_true=True)
    pixels = None
    if "trajs_2d" in names:
        pixels = np.asarray(archive["trajs_2d"], dtype=float)
        if pixels.shape != (*trajectories.shape[:2], 2):
            raise ValueError(f"trajs_2d shape {pixels.shape} does not match trajs_3d")
    return trajectories, visibility, valid, pixels


def select_dynamic_points(
    trajectories: np.ndarray,
    valid: np.ndarray,
    max_points: int = MAX_POINTS,
) -> np.ndarray:
    """Keep the points that move, up to ``max_points``.

    PointOdyssey's annotation file does not name which mesh a point belongs to.
    Motion is the available grouping. The returned indexes are not a verified
    single object.
    """

    finite = np.isfinite(trajectories).all(axis=-1) & valid
    if trajectories.shape[0] < 2:
        moving = np.flatnonzero(finite.any(axis=0))
    else:
        steps = np.linalg.norm(np.diff(trajectories, axis=0), axis=-1)
        usable = finite[:-1] & finite[1:]
        motion = np.where(usable, steps, 0.0).sum(axis=0)
        moving = np.flatnonzero(motion > 1e-4)
        if moving.size == 0:
            moving = np.arange(trajectories.shape[1])
        order = moving[np.argsort(motion[moving])[::-1]]
        return order[:max_points]
    if moving.size == 0:
        moving = np.arange(trajectories.shape[1])
    return moving[:max_points]


def longest_occlusion(visibility: np.ndarray, valid: np.ndarray) -> int:
    longest = 0
    current = 0
    for is_visible, is_valid in zip(visibility, valid, strict=True):
        if bool(is_valid) and not bool(is_visible):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def condition_for_duration(duration: int) -> str:
    if duration <= 0:
        return "no_occlusion"
    if duration <= SHORT_OCCLUSION_MAX:
        return "short_occlusion"
    if duration <= LONGER_CHUNK_MAX:
        return "reappearance_only_in_64"
    return "occlusion_beyond_both"


def sequence_condition(
    visibility: np.ndarray,
    valid: np.ndarray,
    columns: np.ndarray,
) -> tuple[str, int]:
    durations = [
        longest_occlusion(visibility[:, column], valid[:, column]) for column in columns
    ]
    duration = max(durations) if durations else 0
    return condition_for_duration(duration), duration


def build_manifest_from_annotation(
    annotation_path: Path | str,
    sequence_id: str,
    scene_family_id: str,
    split: str,
    frame_stride: int = 1,
    max_frames: int | None = 200,
    max_points: int = MAX_POINTS,
) -> tuple[SequenceManifest, GroundTruth, dict]:
    """Read one annotation file and return a manifest, ground truth, and a note."""

    trajectories, visibility, valid, pixels = load_annotation(annotation_path)
    frame_count = trajectories.shape[0]
    indexes = np.arange(0, frame_count, frame_stride)
    if max_frames is not None:
        indexes = indexes[:max_frames]
    columns = select_dynamic_points(trajectories[indexes], valid[indexes], max_points)
    pixel_rows = _query_pixels(pixels, indexes, columns) if pixels is not None else None
    condition, duration = sequence_condition(visibility[indexes], valid[indexes], columns)
    frame_ids = [int(frame) for frame in indexes]
    query_ids = [f"p{int(column)}" for column in columns]
    ground_truth = GroundTruth(
        ground_truth_version=GROUND_TRUTH_VERSION,
        sequence_id=sequence_id,
        coordinate_frame=COORDINATE_FRAME,
        frame_ids=frame_ids,
        query_ids=query_ids,
        trajectories=trajectories[indexes][:, columns],
        visibility=visibility[indexes][:, columns],
        valid=valid[indexes][:, columns],
    )
    manifest = SequenceManifest(
        manifest_version=MANIFEST_VERSION,
        sequence_id=sequence_id,
        scene_family_id=scene_family_id,
        split=split,
        condition=condition,
        example_origin="selected_existing",
        frame_ids=frame_ids,
        sampling_stride=frame_stride,
        input_height=INPUT_HEIGHT,
        input_width=INPUT_WIDTH,
        queries=[
            QuerySpec(
                query_id,
                (0.0, 0.0) if pixel_rows is None else pixel_rows[index],
                "dynamic_motion_group",
            )
            for index, query_id in enumerate(query_ids)
        ],
        annotation_path="ground_truth.json",
        coordinate_frame=COORDINATE_FRAME,
        overlap=OVERLAP,
        lengths=list(LENGTHS),
    )
    note = {
        "source_annotation": str(annotation_path),
        "longest_occlusion_frames": duration,
        "condition": condition,
        "n_frames_used": len(frame_ids),
        "n_points": len(query_ids),
        "point_selection": (
            "Highest-motion tracks. PointOdyssey annotations do not name the "
            "mesh, so this is a motion group rather than a verified single object."
        ),
        "coordinate_note": (
            "trajs_3d is stored as exported. Confirm it is in the frame-0 camera "
            "before treating scores as Point4D benchmark numbers."
        ),
    }
    return manifest, ground_truth, note


def write_manifest_dir(
    annotation_path: Path | str,
    destination: Path | str,
    sequence_id: str,
    scene_family_id: str,
    split: str,
    frame_stride: int = 1,
    max_frames: int | None = 200,
) -> Path:
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    manifest, ground_truth, note = build_manifest_from_annotation(
        annotation_path,
        sequence_id,
        scene_family_id,
        split,
        frame_stride=frame_stride,
        max_frames=max_frames,
    )
    save_json(folder / "sequence_manifest.json", manifest.to_dict())
    save_json(folder / "ground_truth.json", ground_truth.to_dict())
    save_json(folder / "occlusion_note.json", note)
    return folder


def _query_pixels(
    pixels: np.ndarray,
    frame_indexes: np.ndarray,
    columns: np.ndarray,
) -> list[tuple[float, float]]:
    chosen = pixels[frame_indexes][:, columns]
    output: list[tuple[float, float]] = []
    for column in range(chosen.shape[1]):
        finite = np.flatnonzero(np.isfinite(chosen[:, column]).all(axis=-1))
        if finite.size == 0:
            output.append((0.0, 0.0))
            continue
        xy = chosen[int(finite[0]), column]
        output.append((float(xy[0]), float(xy[1])))
    return output


def _flag_array(
    archive: np.lib.npyio.NpzFile,
    names: tuple[str, ...],
    shape: tuple[int, int],
    default_true: bool = False,
) -> np.ndarray:
    for name in names:
        if name in archive.files:
            values = np.asarray(archive[name])
            if values.shape != shape:
                raise ValueError(f"{name} shape {values.shape} != {shape}")
            return values.astype(bool)
    if default_true:
        return np.ones(shape, dtype=bool)
    raise ValueError(f"annotation is missing {' or '.join(names)}")
