"""Import registered PointOdyssey annotations without inventing query origins.

World trajectories are transformed once into the first selected camera frame.
Queries must be visible, valid, finite and inside that same source image before
motion ranking; pixels are resized into the declared model space. Occlusion
counts describe sampled annotations, not which chunk action can see a return.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    COORDINATE_FRAME, GROUND_TRUTH_VERSION, INPUT_HEIGHT, INPUT_WIDTH,
    LENGTHS, MANIFEST_VERSION, OVERLAP, THREE_WAY_LENGTHS, THREE_WAY_VERSION,
    GroundTruth, QuerySpec, SequenceManifest,
)

MAX_POINTS = 32


def _real_array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must contain real numeric values, not {raw.dtype}')
    return raw.astype(np.float64)


def _flag_array(archive, names, shape):
    for name in names:
        if name in archive.files:
            values = np.asarray(archive[name])
            if values.shape != shape:
                raise ValueError(f'{name} shape {values.shape} != {shape}')
            if (values.dtype.kind not in 'biuf' or not np.isfinite(values).all()
                    or not np.isin(values, (0, 1)).all()):
                raise ValueError(f'{name} must contain only finite boolean/0/1 flags')
            return values.astype(bool)
    raise ValueError(f"annotation is missing {' or '.join(names)}")


def _read_annotation(path):
    with np.load(path, allow_pickle=False) as archive:
        if 'trajs_3d' not in archive.files:
            raise ValueError(f'{path} has no trajs_3d')
        xyz = _real_array(archive['trajs_3d'], 'trajs_3d')
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or min(xyz.shape[:2]) < 1:
            raise ValueError('trajs_3d must be a nonempty (T,N,3) array')
        if 'trajs_2d' not in archive.files:
            raise ValueError('annotation is missing trajs_2d; query pixels cannot be invented')
        uv = _real_array(archive['trajs_2d'], 'trajs_2d')
        if uv.shape != (*xyz.shape[:2], 2):
            raise ValueError(f'trajs_2d shape {uv.shape} does not match trajs_3d')
        visible = _flag_array(archive, ('visibilities', 'visibs'), xyz.shape[:2])
        valid = _flag_array(archive, ('valids', 'valid'), xyz.shape[:2])
        extra = {name: _real_array(archive[name], name) if name in archive.files else None
                 for name in ('extrinsics', 'intrinsics')}
    return xyz, visible, valid, uv, extra


def load_annotation(path):
    """Return numeric trajectories, visibility, validity and mandatory pixels.

    This low-level reader does not declare a coordinate convention. Registration
    and initial-query validation happen in build_manifest_from_annotation.
    """
    return _read_annotation(path)[:4]


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _source_size(annotation_path, source_image_hw, initial_rgb):
    size = None
    if source_image_hw is not None:
        if len(source_image_hw) != 2:
            raise ValueError('source_image_hw must be [height,width]')
        size = tuple(_positive_int(x, 'source_image_hw dimension') for x in source_image_hw)
    image_path = (Path(initial_rgb) if initial_rgb is not None
                  else Path(annotation_path).parent / 'rgbs' / 'rgb_00000.jpg')
    if initial_rgb is not None or image_path.is_file():
        import cv2
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Initial RGB image is unreadable: {image_path}')
        observed = tuple(image.shape[:2])
        if size is not None and size != observed:
            raise ValueError('source_image_hw differs from the initial RGB image')
        return observed, str(image_path.resolve())
    if size is None:
        raise ValueError('Source image size is unknown; pass source_image_hw or initial_rgb, or provide rgbs/rgb_00000.jpg')
    return size, None


def _matrix_frames(value, frame_count, name, shapes):
    if value is None:
        return None
    if value.shape in shapes:
        return np.broadcast_to(value, (frame_count, *value.shape))
    if value.ndim == 3 and value.shape[0] == frame_count and value.shape[1:] in shapes:
        return value
    raise ValueError(f'{name} must be a single supported matrix or one per annotation frame')


def _extrinsics(value, frame_count, indexes):
    matrices = _matrix_frames(value, frame_count, 'extrinsics', ((3, 4), (4, 4)))
    if matrices is None:
        return None
    matrices = np.array(matrices[indexes], copy=True)
    if matrices.shape[-2:] == (3, 4):
        homogeneous = np.broadcast_to(np.eye(4), (len(indexes), 4, 4)).copy()
        homogeneous[:, :3] = matrices
        matrices = homogeneous
    rotation = matrices[:, :3, :3]
    if (not np.isfinite(matrices).all()
            or not np.allclose(matrices[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-6)
            or not np.allclose(rotation @ rotation.swapaxes(-1, -2), np.eye(3), rtol=0, atol=.005)
            or not np.allclose(np.linalg.det(rotation), 1, rtol=0, atol=.005)):
        raise ValueError('extrinsics must be finite rigid world-to-camera transforms')
    return matrices


def _intrinsics(value, frame_count, indexes):
    matrices = _matrix_frames(value, frame_count, 'intrinsics', ((3, 3),))
    if matrices is None:
        return None
    matrices = np.array(matrices[indexes], copy=True)
    if (not np.isfinite(matrices).all() or (matrices[:, (0, 1), (0, 1)] <= 0).any()
            or not np.allclose(matrices[:, 2], [0, 0, 1], rtol=0, atol=1e-6)):
        raise ValueError('intrinsics must be finite perspective matrices with positive focal lengths')
    return matrices


def select_dynamic_points(trajectories, valid, max_points=MAX_POINTS, *, eligible=None):
    """Rank motion only among eligible initial queries; never replace bad pixels.

    This offline annotation selection does not prove a shared mesh/object ID.
    The experiment must separately establish its required object grouping.
    """
    max_points = _positive_int(max_points, 'max_points')
    finite = np.isfinite(trajectories).all(axis=-1) & valid
    candidates = np.flatnonzero(finite[0] if eligible is None else (finite[0] & eligible))
    if not len(candidates):
        raise ValueError('No initially visible, valid, finite, in-bounds query points')
    motion = np.zeros(trajectories.shape[1])
    if len(trajectories) > 1:
        steps = np.linalg.norm(np.diff(trajectories, axis=0), axis=-1)
        motion = np.where(finite[:-1] & finite[1:], steps, 0).sum(axis=0)
    moving = candidates[motion[candidates] > 1e-4]
    if len(moving):
        candidates = moving
    order = np.lexsort((candidates, -motion[candidates]))
    return candidates[order[:max_points]]


def longest_occlusion(visibility, valid):
    longest = current = 0
    for is_visible, is_valid in zip(visibility, valid, strict=True):
        current = current + 1 if bool(is_valid) and not bool(is_visible) else 0
        longest = max(longest, current)
    return longest


def condition_for_duration(duration):
    """A duration alone cannot establish any boundary-specific action benefit."""
    if isinstance(duration, (bool, np.bool_)) or not isinstance(duration, (int, np.integer)) or duration < 0:
        raise ValueError('duration must be a nonnegative integer')
    return 'mixed_natural_occlusions'


def sequence_condition(visibility, valid, columns):
    duration = max((longest_occlusion(visibility[:, c], valid[:, c]) for c in columns), default=0)
    return condition_for_duration(duration), duration


def _projection_check(xyz, uv, visible, valid, extrinsics, intrinsics, source_coordinates, tolerance):
    if intrinsics is None:
        return {'status': 'unavailable', 'reason': 'intrinsics_missing'}
    if extrinsics is None:
        # Explicit frame0_camera inputs can at least validate their initialization.
        camera, pixels, good = xyz[:1], uv[:1], (visible & valid)[:1]
        calibration = intrinsics[:1]
        scope = 'first_selected_frame_only; extrinsics_missing'
    else:
        transforms = extrinsics
        if source_coordinates == COORDINATE_FRAME:
            transforms = extrinsics @ np.linalg.inv(extrinsics[0])
        camera = np.einsum('tij,tnj->tni', transforms[:, :3, :3], xyz) + transforms[:, None, :3, 3]
        pixels, good, calibration = uv, visible & valid, intrinsics
        scope = 'all_selected_frames'
    good = good & np.isfinite(camera).all(-1) & np.isfinite(pixels).all(-1)
    if not good.any() or (camera[..., 2][good] <= 0).any():
        raise ValueError('Projection validation has no usable observations or visible points behind the camera')
    projected = np.einsum('tij,tnj->tni', calibration, camera)
    with np.errstate(divide='ignore', invalid='ignore'):
        pixels_pred = projected[..., :2] / projected[..., 2:]
    # Every query is born in the first selected frame. Its registration cannot
    # be diluted by many correct future observations in the sequence-wide p95.
    initial_errors = np.linalg.norm(pixels_pred[0] - pixels[0], axis=-1)
    if (not good[0].all() or not np.isfinite(initial_errors).all()
            or (initial_errors > tolerance).any()):
        raise ValueError(f'Initial query registration failed the per-point {tolerance:g}px projection check')
    errors = np.linalg.norm(pixels_pred[good] - pixels[good], axis=-1)
    p95 = float(np.quantile(errors, .95))
    if not np.isfinite(errors).all() or p95 > tolerance:
        raise ValueError(f'Camera convention failed the predeclared {tolerance:g}px projection check')
    return {'status': 'passed', 'scope': scope, 'n_observations': len(errors),
            'tolerance_p95_pixels': tolerance, 'median_pixels': float(np.median(errors)),
            'p95_pixels': p95, 'max_pixels': float(errors.max()),
            'initial_n_queries': len(initial_errors), 'tolerance_initial_max_pixels': tolerance,
            'initial_max_pixels': float(initial_errors.max()),
            'initial_p95_pixels': float(np.quantile(initial_errors, .95))}


def build_manifest_from_annotation(annotation_path, sequence_id, scene_family_id, split,
                                   frame_stride=1, max_frames=200, max_points=MAX_POINTS, *,
                                   source_coordinates='world', source_image_hw=None,
                                   initial_rgb=None, lengths=LENGTHS, projection_tolerance_px=2.0,
                                   initial_projection_filter=False, point_selection_strategy='motion'):
    """Register one annotation archive; default world inputs need extrinsics.

    source_image_hw is [height,width] in ORIGINAL pixels. Alternatively provide
    initial_rgb; by default the sibling rgbs/rgb_00000.jpg supplies the size.
    Already registered annotations require explicit source_coordinates='frame0_camera'.
    """
    frame_stride = _positive_int(frame_stride, 'frame_stride')
    max_points = _positive_int(max_points, 'max_points')
    if max_frames is not None:
        if isinstance(max_frames, (bool, np.bool_)) or not isinstance(max_frames, (int, np.integer)) or max_frames < 0:
            raise ValueError('max_frames must be a nonnegative integer or None; zero selects all')
    if source_coordinates not in ('world', COORDINATE_FRAME):
        raise ValueError('source_coordinates must be world or frame0_camera')
    if (isinstance(projection_tolerance_px, (bool, np.bool_))
            or not np.isscalar(projection_tolerance_px) or not np.isfinite(projection_tolerance_px)
            or projection_tolerance_px <= 0):
        raise ValueError('projection_tolerance_px must be finite and positive')
    lengths = tuple(lengths)
    if (any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in lengths)
            or lengths not in (LENGTHS, THREE_WAY_LENGTHS)):
        raise ValueError('Declare legacy lengths 48 64 or three-way lengths 32 48 64')
    version = THREE_WAY_VERSION if lengths == THREE_WAY_LENGTHS else MANIFEST_VERSION
    if not isinstance(sequence_id, str) or not sequence_id.strip() or not isinstance(scene_family_id, str) or not scene_family_id.strip():
        raise ValueError('sequence_id and scene_family_id must be nonempty strings')
    xyz, visible, valid, uv, extra = _read_annotation(annotation_path)
    indexes = np.arange(0, len(xyz), frame_stride)
    if max_frames:
        indexes = indexes[:max_frames]
    h_w, image_path = _source_size(annotation_path, source_image_hw, initial_rgb)
    h, w = h_w
    E = _extrinsics(extra['extrinsics'], len(xyz), indexes)
    K = _intrinsics(extra['intrinsics'], len(xyz), indexes)
    if source_coordinates == 'world' and E is None:
        raise ValueError('World trajectories require extrinsics; already-converted input needs explicit source_coordinates=frame0_camera')
    selected_xyz, selected_uv = xyz[indexes], uv[indexes]
    selected_visible, selected_valid = visible[indexes], valid[indexes]
    anchor = selected_xyz[0]
    if source_coordinates == 'world':
        anchor = anchor @ E[0, :3, :3].T + E[0, :3, 3]
    pixels0 = selected_uv[0]
    initial = (selected_visible[0] & selected_valid[0] & np.isfinite(anchor).all(-1)
               & (anchor[:, 2] > 0) & np.isfinite(pixels0).all(-1)
               & (pixels0[:, 0] >= 0) & (pixels0[:, 0] < w)
               & (pixels0[:, 1] >= 0) & (pixels0[:, 1] < h))
    if type(initial_projection_filter) is not bool:
        raise ValueError('initial_projection_filter must be an explicit boolean')
    initial_projection_rejected = 0
    if initial_projection_filter:
        if K is None:
            raise ValueError('Initial projection eligibility requires intrinsics')
        projected_initial = anchor @ K[0].T
        with np.errstate(divide='ignore', invalid='ignore'):
            projected_initial = projected_initial[:, :2] / projected_initial[:, 2:]
        registration_error = np.linalg.norm(projected_initial - pixels0, axis=-1)
        registered_initial = np.isfinite(registration_error) & (registration_error <= projection_tolerance_px)
        initial_projection_rejected = int(np.sum(initial & ~registered_initial))
        initial = initial & registered_initial
    if point_selection_strategy == 'motion':
        columns = select_dynamic_points(selected_xyz, selected_valid, max_points, eligible=initial)
    elif point_selection_strategy == 'initial_spatial':
        candidates = np.flatnonzero(initial)
        if len(candidates) < max_points:
            raise ValueError('Too few initially registered candidates for spatial selection')
        pixels = pixels0[candidates]
        chosen = [int(np.argmin(np.sum((pixels - pixels.mean(0)) ** 2, axis=1)))]
        distance = np.sum((pixels - pixels[chosen[0]]) ** 2, axis=1)
        for _ in range(max_points - 1):
            distance[chosen] = -1
            chosen.append(int(np.argmax(distance)))
            distance = np.minimum(distance, np.sum((pixels - pixels[chosen[-1]]) ** 2, axis=1))
        columns = candidates[chosen]
    else:
        raise ValueError('Unknown point selection strategy')
    raw_xyz, raw_uv = selected_xyz[:, columns], selected_uv[:, columns]
    selected_visible, selected_valid = selected_visible[:, columns], selected_valid[:, columns]
    projection = _projection_check(raw_xyz, raw_uv, selected_visible, selected_valid,
                                   E, K, source_coordinates, float(projection_tolerance_px))
    registered = (raw_xyz @ E[0, :3, :3].T + E[0, :3, 3]
                  if source_coordinates == 'world' else raw_xyz.copy())
    query_uv = raw_uv[0] * np.asarray([INPUT_WIDTH / w, INPUT_HEIGHT / h])
    frame_ids = indexes.astype(int).tolist()
    query_ids = [f'p{int(column)}' for column in columns]
    condition, duration = sequence_condition(selected_visible, selected_valid, np.arange(len(columns)))
    truth = GroundTruth(GROUND_TRUTH_VERSION, sequence_id, COORDINATE_FRAME, frame_ids,
                        query_ids, registered, selected_visible, selected_valid)
    manifest = SequenceManifest(version, sequence_id, scene_family_id, split, condition,
        'selected_existing', frame_ids, frame_stride, INPUT_HEIGHT, INPUT_WIDTH,
        [QuerySpec(qid, tuple(map(float, pixel)), 'dynamic_motion_group') for qid, pixel in zip(query_ids, query_uv)],
        'ground_truth.json', COORDINATE_FRAME, OVERLAP, list(map(int, lengths)))
    # Validate before returning/writing. GroundTruth v0.1 remains the common schema.
    SequenceManifest.from_dict(manifest.to_dict())
    GroundTruth.from_dict(truth.to_dict())
    note = {'source_annotation': str(Path(annotation_path).resolve()),
            'source_image_hw': [h, w], 'initial_rgb': image_path,
            'annotation_coordinates': source_coordinates, 'export_coordinates': COORDINATE_FRAME,
            'world_to_first_selected_camera': E[0].tolist() if source_coordinates == 'world' else None,
            'projection_validation': projection, 'source_frame_ids': frame_ids,
            'annotation_point_indices': columns.astype(int).tolist(), 'query_ids': query_ids,
            'contract_version': version, 'lengths': list(map(int, lengths)),
            'longest_occlusion_frames': duration, 'condition': condition,
            'duration_unit': f'sampled observations at source stride {frame_stride}; no boundary/action label',
            'n_frames_used': len(frame_ids), 'n_points': len(query_ids),
            'point_selection': 'Initially visible/valid/finite/in-bounds points before offline motion ranking. Original annotation column IDs retained. Motion group is not a verified single object.',
            'coordinate_note': 'World input transformed once by first selected extrinsic; explicit frame0_camera input retained. First-selected-frame source pixels scaled to canonical model resolution; no future-pixel fallback.'}
    if point_selection_strategy != 'motion':
        note['point_selection_strategy'] = point_selection_strategy
        note['point_selection'] = 'Deterministic farthest-pixel spatial sampling among initially visible/valid/finite/in-bounds registered points; no future motion ranking or model-score selection.'
    if initial_projection_filter:
        note['initial_projection_filter'] = True
        note['initial_projection_rejected_count'] = initial_projection_rejected
        note['point_selection'] += ' Initial reprojection eligibility (same declared tolerance) applied before point selection.'
    return manifest, truth, note


def write_manifest_dir(annotation_path, destination, sequence_id, scene_family_id, split,
                       frame_stride=1, max_frames=200, max_points=MAX_POINTS, **registration):
    """Write only a new directory, after registration and both contracts validate."""
    folder = Path(destination)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    manifest, truth, note = build_manifest_from_annotation(
        annotation_path, sequence_id, scene_family_id, split, frame_stride,
        max_frames, max_points, **registration)
    digest = hashlib.sha256()
    with Path(annotation_path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    note['annotation_sha256'] = digest.hexdigest()
    payloads = {'sequence_manifest.json': manifest.to_dict(), 'ground_truth.json': truth.to_dict(),
                'occlusion_note.json': note}
    text = {name: json.dumps(value, indent=2, allow_nan=False) + '\n' for name, value in payloads.items()}
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in text.items():
        with (folder / name).open('x') as stream:
            stream.write(value)
    return folder
