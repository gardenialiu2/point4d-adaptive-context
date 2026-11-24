"""Registration checks use a tiny analytic camera scene, never real datasets."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from adaptive_point4d.contracts import GroundTruth, SequenceManifest
from adaptive_point4d.pointodyssey import (
    build_manifest_from_annotation, condition_for_duration, load_annotation, write_manifest_dir,
)

HW = (400, 600)


def scene():
    count, points = 5, 3
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    translation = np.array([-10., 2., -1.])
    anchor_camera = np.array([[-.2, -.1, 2.], [.2, .1, 2.5], [0., 0., 3.]])
    base_world = (anchor_camera - translation) @ rotation
    velocity = np.array([[.01, 0., 0.], [.03, 0., 0.], [0., .02, 0.]])
    xyz = base_world[None] + np.arange(count)[:, None, None] * velocity[None]
    E = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    E[:, :3, :3] = rotation
    E[:, :3, 3] = translation + np.arange(count)[:, None] * [-.02, .01, 0.]
    K = np.broadcast_to(np.array([[500., 0., 300.], [0., 500., 200.], [0., 0., 1.]]), (count, 3, 3)).copy()
    camera = np.einsum('tij,tnj->tni', E[:, :3, :3], xyz) + E[:, None, :3, 3]
    homogeneous = np.einsum('tij,tnj->tni', K, camera)
    uv = homogeneous[..., :2] / homogeneous[..., 2:]
    return {'trajs_3d': xyz, 'trajs_2d': uv, 'visibs': np.ones((count, points), bool),
            'valids': np.ones((count, points), bool), 'extrinsics': E, 'intrinsics': K}


def save(folder, data):
    path = folder / 'anno.npz'
    np.savez(path, **data)
    return path


def build(path, **kwargs):
    options = {'source_image_hw': HW}
    options.update(kwargs)
    return build_manifest_from_annotation(path, 'clip', 'family', 'train', **options)


def test_world_registration_uses_first_camera_once_and_resizes_initial_pixels(tmp_path):
    data = scene()
    manifest, truth, note = build(save(tmp_path, data))
    columns = note['annotation_point_indices']
    E0 = data['extrinsics'][0]
    expected = data['trajs_3d'][:, columns] @ E0[:3, :3].T + E0[:3, 3]
    np.testing.assert_allclose(truth.trajectories, expected, atol=1e-12)
    np.testing.assert_allclose([q.pixel_xy for q in manifest.queries],
                               data['trajs_2d'][0, columns] * [518 / 600, 294 / 400])
    assert truth.coordinate_frame == manifest.coordinate_frame == 'frame0_camera'
    assert manifest.frame_ids == truth.frame_ids == [0, 1, 2, 3, 4]
    assert truth.query_ids == [f'p{i}' for i in columns]
    assert manifest.condition == 'mixed_natural_occlusions'
    assert note['projection_validation']['p95_pixels'] < 1e-10
    assert note['projection_validation']['n_observations'] == 15
    # A moving camera must not turn ground truth into per-frame camera coordinates.
    moving_camera = np.einsum('tij,tnj->tni', data['extrinsics'][:, :3, :3], data['trajs_3d'])
    moving_camera += data['extrinsics'][:, None, :3, 3]
    assert not np.allclose(truth.trajectories[-1], moving_camera[-1, columns])


def test_explicit_frame0_opt_in_preserves_registered_values_and_checks_initial_projection(tmp_path):
    data = scene()
    E0 = data['extrinsics'][0]
    expected = data['trajs_3d'] @ E0[:3, :3].T + E0[:3, 3]
    data['trajs_3d'] = expected
    del data['extrinsics']
    path = save(tmp_path, data)
    with pytest.raises(ValueError, match='World trajectories require extrinsics'):
        build(path)
    manifest, truth, note = build(path, source_coordinates='frame0_camera')
    np.testing.assert_allclose(truth.trajectories, expected[:, note['annotation_point_indices']])
    assert note['projection_validation']['scope'].startswith('first_selected_frame_only')
    assert note['world_to_first_selected_camera'] is None
    assert manifest.manifest_version == truth.ground_truth_version == '0.1'


def test_explicit_frame0_with_original_calibration_projects_all_frames(tmp_path):
    data = scene()
    E0 = data['extrinsics'][0]
    data['trajs_3d'] = data['trajs_3d'] @ E0[:3, :3].T + E0[:3, 3]
    _, _, note = build(save(tmp_path, data), source_coordinates='frame0_camera')
    assert note['projection_validation']['scope'] == 'all_selected_frames'
    assert note['projection_validation']['p95_pixels'] < 1e-10


@pytest.mark.parametrize('bad_initial', ['hidden', 'invalid', 'nan_pixel', 'nan_xyz', 'out_of_bounds'])
def test_initial_filter_precedes_motion_ranking_and_never_uses_future_pixels(tmp_path, bad_initial):
    data = scene()
    if bad_initial == 'hidden': data['visibs'][0, 1] = False
    elif bad_initial == 'invalid': data['valids'][0, 1] = False
    elif bad_initial == 'nan_pixel': data['trajs_2d'][0, 1] = np.nan
    elif bad_initial == 'nan_xyz': data['trajs_3d'][0, 1] = np.nan
    else: data['trajs_2d'][0, 1] = [600., 200.]
    manifest, _, note = build(save(tmp_path, data), max_points=1)
    assert manifest.queries[0].query_id == 'p2'  # p1 has highest motion but cannot initialize.
    assert note['annotation_point_indices'] == [2]
    np.testing.assert_allclose(manifest.queries[0].pixel_xy, data['trajs_2d'][0, 2] * [518 / 600, 294 / 400])


def test_no_initial_pixels_or_no_initially_visible_points_fail_without_output(tmp_path):
    for kind in ('missing', 'all_nan', 'all_hidden'):
        data = scene()
        if kind == 'missing': del data['trajs_2d']
        elif kind == 'all_nan': data['trajs_2d'][0] = np.nan
        else: data['visibs'][0] = False
        path = save(tmp_path, data)
        out = tmp_path / kind
        with pytest.raises(ValueError):
            write_manifest_dir(path, out, 'clip', 'family', 'train', source_image_hw=HW)
        assert not out.exists()


def test_source_size_default_rgb_reader_explicit_rgb_and_mismatch(tmp_path):
    path = save(tmp_path, scene())
    with pytest.raises(ValueError, match='Source image size is unknown'):
        build(path, source_image_hw=None)
    folder = tmp_path / 'rgbs'
    folder.mkdir()
    image = folder / 'rgb_00000.jpg'
    assert cv2.imwrite(str(image), np.zeros((*HW, 3), np.uint8))
    manifest, _, note = build(path, source_image_hw=None)
    assert note['source_image_hw'] == list(HW) and note['initial_rgb'] == str(image.resolve())
    assert manifest.input_width == 518 and manifest.input_height == 294
    with pytest.raises(ValueError, match='differs from the initial RGB'):
        build(path, source_image_hw=(200, 300))
    with pytest.raises(ValueError, match='unreadable'):
        build(path, initial_rgb=tmp_path / 'missing.png')


@pytest.mark.parametrize('invalid', ['extrinsic_shape', 'extrinsic_nan', 'nonrigid', 'homogeneous_row', 'intrinsic_shape', 'negative_focal', 'projection_mismatch'])
def test_malformed_calibration_and_wrong_camera_convention_fail_before_writing(tmp_path, invalid):
    data = scene()
    if invalid == 'extrinsic_shape': data['extrinsics'] = np.zeros((5, 2, 3))
    elif invalid == 'extrinsic_nan': data['extrinsics'][0, 0, 0] = np.nan
    elif invalid == 'nonrigid': data['extrinsics'][0, :3, :3] *= 2
    elif invalid == 'homogeneous_row': data['extrinsics'][0, 3, 0] = 1
    elif invalid == 'intrinsic_shape': data['intrinsics'] = np.ones((5, 3, 4))
    elif invalid == 'negative_focal': data['intrinsics'][0, 0, 0] = -1
    else: data['trajs_2d'] += [30., 0.]
    path = save(tmp_path, data)
    out = tmp_path / 'output'
    with pytest.raises(ValueError):
        write_manifest_dir(path, out, 'clip', 'family', 'train', source_image_hw=HW)
    assert not out.exists()


def test_missing_intrinsics_is_not_reported_as_projection_verified(tmp_path):
    data = scene()
    del data['intrinsics']
    _, _, note = build(save(tmp_path, data))
    assert note['projection_validation'] == {'status': 'unavailable', 'reason': 'intrinsics_missing'}


def test_legacy_and_three_way_menus_preserve_ground_truth_v01_ids_and_source_frames(tmp_path):
    path = save(tmp_path, scene())
    legacy, _, _ = build(path)
    assert legacy.manifest_version == '0.1' and legacy.lengths == [48, 64]
    manifest, truth, note = build(path, lengths=(32, 48, 64), frame_stride=2, max_frames=2)
    assert manifest.manifest_version == '0.2' and manifest.lengths == [32, 48, 64]
    assert truth.ground_truth_version == '0.1'
    assert manifest.frame_ids == truth.frame_ids == [0, 2]
    assert manifest.sampling_stride == 2
    assert truth.query_ids == [f'p{i}' for i in note['annotation_point_indices']]
    SequenceManifest.from_dict(manifest.to_dict())
    GroundTruth.from_dict(truth.to_dict())
    assert len(build(path, max_frames=0)[0].frame_ids) == 5
    for menu in ([32, 48], [48, 32, 64], [32, 48, 64, 64]):
        with pytest.raises(ValueError, match='Declare legacy lengths'):
            build(path, lengths=menu)


def test_hidden_duration_is_not_an_action_or_reappearance_label(tmp_path):
    data = scene()
    data['visibs'][1:, 1] = False  # No reappearance anywhere.
    _, _, note = build(save(tmp_path, data), max_points=1)
    assert note['longest_occlusion_frames'] == 4
    assert note['condition'] == 'mixed_natural_occlusions'
    for duration in (0, 1, 39, 40, 45, 64, 65, 100):
        assert condition_for_duration(duration) == 'mixed_natural_occlusions'


def test_existing_output_is_untouched_even_when_the_new_input_is_missing(tmp_path):
    out = tmp_path / 'existing'
    out.mkdir()
    for name in ('sequence_manifest.json', 'ground_truth.json', 'occlusion_note.json'):
        (out / name).write_text('existing frozen artifact')
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        write_manifest_dir(tmp_path / 'missing.npz', out, 'clip', 'family', 'train')
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


@pytest.mark.parametrize('change', ['missing_valid', 'missing_visible', 'bad_flag', 'nan_flag', 'flag_layout', 'pixel_layout', 'object_array', 'empty_frames'])
def test_bad_numeric_layouts_flags_and_pickle_objects_are_rejected(tmp_path, change):
    data = scene()
    if change == 'missing_valid': del data['valids']
    elif change == 'missing_visible': del data['visibs']
    elif change == 'bad_flag': data['valids'] = np.full((5, 3), 2)
    elif change == 'nan_flag': data['visibs'] = np.full((5, 3), np.nan)
    elif change == 'flag_layout': data['valids'] = np.ones((3, 5), bool)
    elif change == 'pixel_layout': data['trajs_2d'] = np.zeros((5, 3, 3))
    elif change == 'object_array': data['trajs_3d'] = data['trajs_3d'].astype(object)
    else: data['trajs_3d'] = np.zeros((0, 3, 3))
    with pytest.raises(ValueError):
        load_annotation(save(tmp_path, data))


@pytest.mark.parametrize('options', [
    {'frame_stride': 0}, {'frame_stride': True}, {'max_frames': -1}, {'max_frames': True},
    {'max_points': 0}, {'max_points': False}, {'source_image_hw': (0, 600)},
    {'source_image_hw': (400, True)}, {'source_coordinates': 'camera_per_frame'},
    {'projection_tolerance_px': 0}, {'projection_tolerance_px': np.inf}, {'projection_tolerance_px': True},
])
def test_invalid_options_do_not_create_output_directories(tmp_path, options):
    path = save(tmp_path, scene())
    out = tmp_path / 'output'
    kwargs = {'source_image_hw': HW, **options}
    with pytest.raises(ValueError):
        write_manifest_dir(path, out, 'clip', 'family', 'train', **kwargs)
    assert not out.exists()


def test_cli_registration_flags_and_new_output_files(tmp_path):
    path = save(tmp_path, scene())
    spec = importlib.util.spec_from_file_location('pointodyssey_import_cli', Path(__file__).resolve().parents[1] / 'scripts/import_pointodyssey.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    out = tmp_path / 'output'
    args = ['--annotation', str(path), '--out', str(out), '--sequence-id', 'clip', '--scene-family', 'family',
            '--source-image-hw', '400', '600', '--lengths', '32', '48', '64', '--max-frames', '0', '--max-points', '1']
    cli.main(args)
    manifest = json.loads((out / 'sequence_manifest.json').read_text())
    truth = json.loads((out / 'ground_truth.json').read_text())
    note = json.loads((out / 'occlusion_note.json').read_text())
    assert manifest['manifest_version'] == '0.2' and manifest['lengths'] == [32, 48, 64]
    assert manifest['queries'][0]['query_id'] == 'p1'
    assert truth['ground_truth_version'] == '0.1' and truth['frame_ids'] == list(range(5))
    assert note['projection_validation']['status'] == 'passed' and len(note['annotation_sha256']) == 64
    with pytest.raises(FileExistsError):
        cli.main(args)


def static_camera_scene(count=200, points=1, initial_error=0.0):
    xyz = np.zeros((count, points, 3))
    xyz[..., 2] = 2
    uv = np.full((count, points, 2), 50.0)
    uv[0, 0, 0] += initial_error
    return {'trajs_3d': xyz, 'trajs_2d': uv,
            'visibs': np.ones((count, points), bool), 'valids': np.ones((count, points), bool),
            'extrinsics': np.broadcast_to(np.eye(4), (count, 4, 4)).copy(),
            'intrinsics': np.broadcast_to(np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]),
                                          (count, 3, 3)).copy()}


@pytest.mark.parametrize('source_coordinates,keep_extrinsics', [
    ('world', True), ('frame0_camera', True), ('frame0_camera', False),
])
def test_bad_initial_query_cannot_be_diluted_by_199_correct_future_frames(tmp_path, source_coordinates, keep_extrinsics):
    data = static_camera_scene(initial_error=30.0)
    if not keep_extrinsics:
        del data['extrinsics']
    path = save(tmp_path, data)
    out = tmp_path / 'output'
    with pytest.raises(ValueError, match='Initial query registration failed the per-point 2px'):
        write_manifest_dir(path, out, 'clip', 'family', 'train', source_image_hw=(100, 100),
                           source_coordinates=source_coordinates)
    assert not out.exists()


@pytest.mark.parametrize('source_coordinates,keep_extrinsics', [
    ('world', True), ('frame0_camera', True), ('frame0_camera', False),
])
def test_low_initial_error_passes_with_separate_initial_max_and_p95_provenance(tmp_path, source_coordinates, keep_extrinsics):
    data = static_camera_scene(initial_error=1.5)
    if not keep_extrinsics:
        del data['extrinsics']
    manifest, _, note = build(save(tmp_path, data), source_image_hw=(100, 100),
                               source_coordinates=source_coordinates)
    check = note['projection_validation']
    assert check['status'] == 'passed' and check['initial_n_queries'] == 1
    assert check['initial_max_pixels'] == check['initial_p95_pixels'] == 1.5
    assert check['tolerance_initial_max_pixels'] == check['tolerance_p95_pixels'] == 2.0
    assert check['n_observations'] == (200 if keep_extrinsics else 1)
    assert check['p95_pixels'] == (0 if keep_extrinsics else 1.5)
    np.testing.assert_allclose(manifest.queries[0].pixel_xy, [51.5 * 518 / 100, 50 * 294 / 100])


def test_each_initial_query_must_pass_even_when_initial_and_global_p95_are_zero(tmp_path):
    # One failure among32 queries is below either p95 statistic's tail cutoff.
    data = static_camera_scene(points=32, initial_error=30.0)
    path = save(tmp_path, data)
    out = tmp_path / 'output'
    with pytest.raises(ValueError, match='Initial query registration failed the per-point'):
        write_manifest_dir(path, out, 'clip', 'family', 'train', source_image_hw=(100, 100))
    assert not out.exists()


def test_opt_in_initial_registration_filter_preserves_ids_and_strict_tolerance(tmp_path):
    data=scene();data['trajs_2d'][0,1,0]+=3
    path=save(tmp_path,data)
    with pytest.raises(ValueError,match='Initial query registration'):
        build(path,max_points=1)
    manifest,truth,note=build(path,max_points=1,initial_registration_filter=True)
    assert note['annotation_point_indices']==[2]
    assert note['initial_registration_excluded_points']==1
    assert manifest.queries[0].query_id=='p2'
    assert note['projection_validation']['tolerance_initial_max_pixels']==2
    # Future registration failures are still fatal, never filtered away.
    data['trajs_2d'][1:,2,0]+=5
    with pytest.raises(ValueError,match='Camera convention'):
        build(save(tmp_path,data),max_points=1,initial_registration_filter=True)


def test_initial_registration_filter_cannot_lower_declared_query_count(tmp_path):
    data=scene();data['trajs_2d'][0,:,0]+=20
    with pytest.raises(ValueError,match='too few initially registered'):
        build(save(tmp_path,data),max_points=2,initial_registration_filter=True)


def test_diagnostic_test_projection_preserves_failure_and_initial_gate(tmp_path):
    data=scene();data['trajs_2d'][1:,:,0]+=3
    path=save(tmp_path,data)
    options=dict(source_image_hw=HW,max_points=3,lengths=(32,48,64,80,96,128))
    with pytest.raises(ValueError,match='Camera convention failed'):
        build_manifest_from_annotation(path,'clip','family','test',**options)
    _,_,note=build_manifest_from_annotation(path,'clip','family','test',diagnostic_projection=True,**options)
    assert note['projection_validation']['status']=='failed'
    assert note['projection_validation']['p95_pixels']>2
    assert note['diagnostic_projection'] is True
    with pytest.raises(ValueError,match='restricted to test'):
        build_manifest_from_annotation(path,'clip','family','train',diagnostic_projection=True,**options)
    data['trajs_2d'][0,:,0]+=3;path=save(tmp_path,data)
    with pytest.raises(ValueError,match='Initial query registration'):
        build_manifest_from_annotation(path,'clip','family','test',diagnostic_projection=True,**options)
