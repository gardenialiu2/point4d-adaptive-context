"""CPU registration-to-RGB bridge and frozen new-study split verification.

Preparing one clip proves input identities, not study/policy/GPU readiness.
The study declaration is a separate freeze after every clip's runner exists.
No network, model, scheduler, weights, or GPU calls are made here.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np

from adaptive_point4d.contracts import (
    GroundTruth, SequenceManifest, INPUT_HEIGHT, INPUT_WIDTH, validate_split_isolation,
)
from adaptive_point4d.inputs import array_sha256, load_inputs
from adaptive_point4d.pointodyssey import build_manifest_from_annotation

STUDY_KIND = 'point4d_study_split_manifest'
PILOT_TOKENS = ('r4newf', 'scened7803183rd')


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def identity_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(value, name):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{name} must be a lowercase SHA256')
    return value


def _pilot(sequence, family):
    normalized = re.sub('[^a-z0-9]', '', f'{sequence} {family}'.lower())
    return any(token in normalized for token in PILOT_TOKENS)


def _same_truth(actual, expected):
    for key in ('ground_truth_version', 'sequence_id', 'coordinate_frame', 'frame_ids', 'query_ids'):
        if getattr(actual, key) != getattr(expected, key):
            raise ValueError(f'imported ground truth {key} differs from source annotations')
    for key in ('trajectories', 'visibility', 'valid'):
        if not np.array_equal(getattr(actual, key), getattr(expected, key), equal_nan=True):
            raise ValueError(f'imported ground truth {key} differs from registered source annotations')


def _verified_projection(projection, n_points):
    if projection.get('status') != 'passed':
        return False
    names = ('tolerance_p95_pixels', 'tolerance_initial_max_pixels', 'p95_pixels',
             'initial_max_pixels', 'initial_p95_pixels')
    if any(type(projection.get(name)) not in (int, float) or not np.isfinite(projection[name]) for name in names):
        return False
    initial_tolerance, p95_tolerance = projection['tolerance_initial_max_pixels'], projection['tolerance_p95_pixels']
    return (0 < initial_tolerance <= 2 and 0 < p95_tolerance <= 2
            and projection.get('scope') == 'all_selected_frames'
            and 0 <= projection['initial_max_pixels'] <= initial_tolerance
            and 0 <= projection['initial_p95_pixels'] <= initial_tolerance
            and 0 <= projection['p95_pixels'] <= p95_tolerance
            and projection.get('initial_n_queries') == n_points)


def _rgb_listing(rgb_directory, source_ids, source_hw):
    folder = Path(rgb_directory).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = sorted(path for path in folder.iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    # load_inputs numbers sorted directory positions. Ensure those positions
    # really are annotation IDs, including skipped strided source images.
    for index, path in enumerate(files):
        match = re.fullmatch(r'rgb_(\d+)\.(jpg|jpeg|png)', path.name, re.IGNORECASE)
        if not path.is_file() or match is None or int(match.group(1)) != index:
            raise ValueError('RGB listing must be a gap-free ordered rgb_INDEX image prefix; sorted positions must equal source IDs')
    if not files or max(source_ids) >= len(files):
        raise ValueError('RGB directory is missing a selected annotation source frame')
    selected = []
    for frame in source_ids:
        image = cv2.imread(str(files[frame]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'RGB source frame {frame} is unreadable')
        if list(image.shape[:2]) != list(source_hw):
            raise ValueError(f'RGB source frame {frame} dimensions differ from registration note')
        selected.append({'frame_id': frame, 'name': files[frame].name,
                         'sha256': sha256_file(files[frame]), 'source_image_hw': list(image.shape[:2])})
    return folder, [path.name for path in files], selected


def prepare_rgb_inputs(imported_directory, rgb_directory, annotation_path, destination, *, diagnostic_only=False):
    """Create one new runner manifest after recomputing all importer identities.

    The caller must separately freeze all study splits. Diagnostic opt-in can
    expose unverified projection or old pilot inputs, but cannot pass the study
    verifier. It never repairs calibration, relabels splits, or invents pixels.
    """
    original_output = Path(destination)
    if original_output.exists() or original_output.is_symlink():
        raise FileExistsError(original_output)
    imported, rgb, annotation, output = map(lambda value: Path(value).resolve(),
                                           (imported_directory, rgb_directory, annotation_path, destination))
    if type(diagnostic_only) is not bool:
        raise ValueError('diagnostic_only must be an explicit boolean')
    manifest_path, truth_path, note_path = [imported / name for name in
        ('sequence_manifest.json', 'ground_truth.json', 'occlusion_note.json')]
    manifest = SequenceManifest.from_dict(_read(manifest_path))
    truth = GroundTruth.from_dict(_read(truth_path)); note = _read(note_path)
    annotation_hash = sha256_file(annotation)
    if _sha(note.get('annotation_sha256'), 'note.annotation_sha256') != annotation_hash:
        raise ValueError('source annotation SHA256 differs from the importer receipt')
    if (truth.sequence_id != manifest.sequence_id or truth.frame_ids != manifest.frame_ids
            or truth.query_ids != [query.query_id for query in manifest.queries]
            or truth.coordinate_frame != manifest.coordinate_frame):
        raise ValueError('imported sequence/ground-truth identities or query order differ')
    if manifest.annotation_path != 'ground_truth.json':
        raise ValueError('corrected importer bridge expects its local ground_truth.json contract')
    if (manifest.input_height, manifest.input_width) != (INPUT_HEIGHT, INPUT_WIDTH):
        raise ValueError('runner inputs must use canonical image_hw [294,518]')
    frames = manifest.frame_ids
    if (not frames or any(type(frame) is not int or frame < 0 for frame in frames)
            or frames != [frames[0] + index * manifest.sampling_stride for index in range(len(frames))]):
        raise ValueError('selected source IDs must be a positive-stride arithmetic sequence')
    if frames[0] != 0:
        raise ValueError('current corrected importer starts at annotation frame0; shifted IDs require an explicit importer revision')
    if note.get('source_frame_ids') != frames or note.get('query_ids') != truth.query_ids:
        raise ValueError('importer note frame/query IDs differ from the contracts')
    if note.get('contract_version') != manifest.manifest_version or note.get('lengths') != manifest.lengths:
        raise ValueError('importer note version/action menu differs')
    projection = note.get('projection_validation', {})
    verified = _verified_projection(projection, len(manifest.queries))
    pilot = _pilot(manifest.sequence_id, manifest.scene_family_id)
    if not diagnostic_only and (not verified or pilot):
        raise ValueError('new-study bridge requires verified initial/all-applicable projection and non-pilot families; diagnostic-only opt-in cannot enter final study')
    tolerance = projection.get('tolerance_p95_pixels', 2.)
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or not 0 < tolerance <= 2:
        raise ValueError('projection tolerance must remain within the predeclared 2px bound')
    expected, expected_truth, expected_note = build_manifest_from_annotation(
        annotation, manifest.sequence_id, manifest.scene_family_id, manifest.split,
        frame_stride=manifest.sampling_stride, max_frames=len(frames), max_points=len(manifest.queries),
        source_coordinates=note.get('annotation_coordinates'), source_image_hw=note.get('source_image_hw'),
        initial_rgb=rgb / 'rgb_00000.jpg' if (rgb / 'rgb_00000.jpg').is_file() else None,
        lengths=manifest.lengths, projection_tolerance_px=float(tolerance),
        initial_projection_filter=note.get('initial_projection_filter', False),
        point_selection_strategy=note.get('point_selection_strategy', 'motion'))
    if manifest.to_dict() != expected.to_dict():
        raise ValueError('imported manifest query pixels/IDs/frames differ from the corrected source registration')
    _same_truth(truth, expected_truth)
    for key in ('source_image_hw', 'world_to_first_selected_camera', 'projection_validation',
                'annotation_point_indices', 'n_frames_used', 'n_points'):
        if note.get(key) != expected_note.get(key):
            raise ValueError(f'importer note {key} differs from recomputed registration')
    for key in ('initial_projection_filter', 'initial_projection_rejected_count', 'point_selection_strategy'):
        if note.get(key) != expected_note.get(key):
            raise ValueError(f'importer note {key} differs from recomputed initial eligibility')
    rgb, listing, selected = _rgb_listing(rgb, frames, note['source_image_hw'])
    metadata = {'bridge_version': 1, 'diagnostic_only': diagnostic_only, 'pilot_family': pilot,
        'projection_status': 'passed' if verified else 'unverified',
        'projection_validation': projection, 'annotation_sha256': annotation_hash,
        'sequence_manifest_sha256': sha256_file(manifest_path), 'ground_truth_sha256': sha256_file(truth_path),
        'importer_note_sha256': sha256_file(note_path), 'source_image_hw': note['source_image_hw'],
        'source_frame_ids': frames, 'query_ids': truth.query_ids,
        'source_rgb_listing_sha256': identity_hash(listing), 'source_rgb_identity_sha256': identity_hash(selected)}
    spec = {'schema_version': 1, 'sequence_id': manifest.sequence_id, 'split': manifest.split,
        'purpose': 'diagnostic_only' if diagnostic_only else 'verified_inputs_pending_study_freeze',
        'input': os.path.relpath(rgb, output), 'start_frame': frames[0], 'frame_step': manifest.sampling_stride,
        'max_frames': len(frames), 'image_hw': [INPUT_HEIGHT, INPUT_WIDTH],
        'queries': {'type': 'explicit', 'uv': [list(query.pixel_xy) for query in manifest.queries], 'ids': truth.query_ids},
        'input_bridge': metadata}
    # Round-trip the real loader before publishing output. Only this tiny JSON
    # lives in temp storage; all source RGBs stay at the supplied source location.
    with tempfile.TemporaryDirectory(prefix='point4d-input-preflight-') as temp:
        path = Path(temp) / 'runner_manifest.json'
        staged = dict(spec); staged['input'] = str(rgb)
        path.write_text(json.dumps(staged, allow_nan=False))
        images, uv, ids, actual_frames, info = load_inputs(path)
        if (actual_frames.tolist() != frames or ids.tolist() != truth.query_ids
                or not np.array_equal(uv, np.asarray(spec['queries']['uv'], dtype=np.float32))):
            raise ValueError('actual load_inputs roundtrip changed frame/query identities')
        metadata.update({key: info[key] for key in ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256')})
        del images
    receipt = {'bridge_version': 1, 'status': 'diagnostic_only' if diagnostic_only else 'prepared_inputs_pending_study_freeze',
        'final_study_ready': False, 'sequence_id': manifest.sequence_id, 'scene_family_id': manifest.scene_family_id,
        'split': manifest.split, 'ground_truth_registered': True, **metadata,
        'selected_rgb_files': selected, 'source_rgb_listing': listing,
        'provenance': {'sequence_manifest': os.path.relpath(manifest_path, output),
                       'ground_truth': os.path.relpath(truth_path, output),
                       'importer_note': os.path.relpath(note_path, output),
                       'annotation': os.path.relpath(annotation, output)},
        'limits': 'Input registration/loader verified only. Scene splits, runnable policies, measurement adapter and GPU execution gates are separate.'}
    text = json.dumps(spec, indent=2, allow_nan=False) + '\n'
    receipt['runner_manifest_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'runner_manifest.json').write_text(text)
    (output / 'input_bridge.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    return receipt


def validate_study_declaration(path):
    """Verify all declared split identities/artifact hashes, without RGB decoding.

    Artifact refs are {path,sha256}; paths are relative to the declaration. GT
    files are fingerprinted only, not parsed into target arrays. Val adapters
    must independently revalidate actual RGB/scorer identities at execution.
    """
    path = Path(path).resolve(); raw = _read(path)
    if (raw.get('schema_version') != 1 or type(raw.get('schema_version')) is not int
            or raw.get('kind') != STUDY_KIND or not isinstance(raw.get('sequences'), list) or not raw['sequences']):
        raise ValueError('expected point4d_study_split_manifest schema_version=1 with sequences')
    manifests, normalized, ids, seen_paths, seen_input_hashes = [], [], set(), set(), set()
    split_families = {split: set() for split in ('train', 'val', 'test')}
    for entry in raw['sequences']:
        if entry.get('sequence_id') in ids or entry.get('split') not in split_families:
            raise ValueError('study sequence IDs must be unique and splits train/val/test')
        paths = {}
        for key in ('sequence_manifest', 'runner_manifest', 'ground_truth'):
            ref = entry.get(key)
            if not isinstance(ref, dict) or not isinstance(ref.get('path'), str) or Path(ref['path']).is_absolute():
                raise ValueError('study artifact references must declare relative path and SHA256')
            artifact = (path.parent / ref['path']).resolve()
            if sha256_file(artifact) != _sha(ref.get('sha256'), key + '.sha256'):
                raise ValueError(f'{key} artifact SHA256 differs from the frozen study')
            if artifact in seen_paths:
                raise ValueError('study cannot reuse an input artifact under another sequence')
            seen_paths.add(artifact); paths[key] = artifact
        manifest = SequenceManifest.from_dict(_read(paths['sequence_manifest']))
        if manifest.example_origin == 'synthetic_fixture':
            raise ValueError('synthetic contract fixtures cannot become final study declarations')
        if manifest.sampling_stride != 1:
            raise ValueError('current policy/window export contract requires consecutive source IDs (study stride 1)')
        pixels = np.asarray([query.pixel_xy for query in manifest.queries], dtype=np.float32)
        query_ids = [query.query_id for query in manifest.queries]
        if ((manifest.input_height, manifest.input_width) != (INPUT_HEIGHT, INPUT_WIDTH)
                or not np.isfinite(pixels).all() or (pixels < 0).any()
                or (pixels[:, 0] >= INPUT_WIDTH).any() or (pixels[:, 1] >= INPUT_HEIGHT).any()):
            raise ValueError('study query pixels/dimensions must use finite in-bounds canonical model space')
        if any(entry.get(key) != getattr(manifest, key) for key in ('sequence_id', 'scene_family_id', 'split')):
            raise ValueError('study identity/family/split differs from sequence manifest')
        if _pilot(manifest.sequence_id, manifest.scene_family_id):
            raise ValueError('inspected pilot families cannot enter any new-study train/val/test split')
        runner = _read(paths['runner_manifest']); bridge = runner.get('input_bridge')
        if not isinstance(bridge, dict) or bridge.get('bridge_version') != 1:
            raise ValueError('runner is missing corrected-importer input bridge provenance')
        if (bridge.get('diagnostic_only') is not False or bridge.get('pilot_family') is not False
                or bridge.get('projection_status') != 'passed'
                or not _verified_projection(bridge.get('projection_validation', {}), len(manifest.queries))):
            raise ValueError('diagnostic/unverified input bridges cannot enter the frozen study')
        if (bridge.get('sequence_manifest_sha256') != entry['sequence_manifest']['sha256']
                or bridge.get('ground_truth_sha256') != entry['ground_truth']['sha256']):
            raise ValueError('runner importer artifact hashes differ from study declarations')
        for key in ('annotation_sha256', 'source_rgb_listing_sha256', 'source_rgb_identity_sha256',
                    'processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256', 'importer_note_sha256'):
            _sha(bridge.get(key), 'input_bridge.' + key)
        if (bridge['query_uv_sha256'] != array_sha256(pixels)
                or bridge['query_ids_sha256'] != array_sha256(np.asarray(query_ids))):
            raise ValueError('runner query identity hashes differ from the frozen query pixels/order')
        frames = manifest.frame_ids
        if (type(runner.get('schema_version')) is not int or type(runner.get('start_frame')) is not int
                or type(runner.get('frame_step')) is not int or type(runner.get('max_frames')) is not int
                or runner['start_frame'] < 0 or runner['frame_step'] < 1 or runner['max_frames'] < 1):
            raise ValueError('runner sampling/version fields must be explicit valid integers')
        expected_frames = [runner.get('start_frame', -1) + index * runner.get('frame_step', 0) for index in range(len(frames))]
        if (not isinstance(runner.get('input'), str) or not runner['input']
                or runner.get('schema_version') != 1 or runner.get('sequence_id') != manifest.sequence_id
                or runner.get('split') != manifest.split or runner.get('image_hw') != [INPUT_HEIGHT, INPUT_WIDTH]
                or runner.get('max_frames') != len(frames) or expected_frames != frames
                or bridge.get('source_frame_ids') != frames
                or runner.get('queries') != {'type': 'explicit', 'ids': [query.query_id for query in manifest.queries],
                    'uv': [list(query.pixel_xy) for query in manifest.queries]}
                or bridge.get('query_ids') != [query.query_id for query in manifest.queries]):
            raise ValueError('runner frame/query/pixel/resolution identities differ from imported manifest')
        if bridge['source_rgb_identity_sha256'] in seen_input_hashes:
            raise ValueError('study cannot relabel duplicate selected RGB identities as another scene')
        seen_input_hashes.add(bridge['source_rgb_identity_sha256'])
        manifests.append(manifest); ids.add(manifest.sequence_id)
        split_families[manifest.split].add(manifest.scene_family_id)
        normalized.append({**entry, 'loaded_sequence_manifest': manifest.to_dict(),
                           'resolved_paths': {key: str(value) for key, value in paths.items()}})
    validate_split_isolation(manifests)
    if any(not families for families in split_families.values()):
        raise ValueError('all train/val/test scene families must be predeclared before study use')
    return {**raw, 'sequences': normalized, 'validation': {
        'status': 'study_artifact_identities_verified', 'study_sha256': sha256_file(path),
        'split_families': {key: sorted(value) for key, value in split_families.items()},
        'rgb_bytes_revalidated': False, 'gpu_ready': False, 'policy_or_measurement_adapter_ready': False,
        'note': 'Frozen artifact metadata/hash and family isolation checked; actual val/test execution must revalidate RGB and scorer inputs.'}}
