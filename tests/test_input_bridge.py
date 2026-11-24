"""Analytic source registration and tiny generated RGBs; no real dataset/GPU."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from adaptive_point4d.input_bridge import (
    prepare_rgb_inputs, validate_study_declaration, sha256_file, identity_hash,
)
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.pointodyssey import write_manifest_dir

ROOT = Path(__file__).resolve().parents[1]
HW = (20, 30)


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + '\n')


def clip(root, name='new-scene', split='val', marker=20, *, stride=1, calibrated=True, source_coordinates='world'):
    folder = root / name; folder.mkdir(); rgbs = folder / 'rgbs'; rgbs.mkdir()
    T, N = 5, 2
    xyz = np.zeros((T, N, 3)); xyz[..., 2] = 2.
    xyz[:, 0, 0] = -.2 + np.arange(T) * .02
    xyz[:, 1, 0] = .2 + np.arange(T) * .04
    E = np.broadcast_to(np.eye(4), (T, 4, 4)).copy()
    K = np.array([[20., 0., 15.], [0., 20., 10.], [0., 0., 1.]])
    projected = xyz @ K.T
    data = {'trajs_3d': xyz, 'trajs_2d': projected[..., :2] / projected[..., 2:],
            'visibs': np.ones((T, N), bool), 'valids': np.ones((T, N), bool), 'extrinsics': E}
    if calibrated: data['intrinsics'] = K
    if source_coordinates == 'frame0_camera': del data['extrinsics']
    annotation = folder / 'anno.npz'; np.savez(annotation, **data)
    for index in range(T):
        assert cv2.imwrite(str(rgbs / f'rgb_{index:05d}.png'), np.full((*HW, 3), marker + index, np.uint8))
    imported = folder / 'imported'
    write_manifest_dir(annotation, imported, name, name + '-family', split,
                       source_image_hw=HW, frame_stride=stride, lengths=(32, 48, 64), source_coordinates=source_coordinates)
    return {'folder': folder, 'rgb': rgbs, 'annotation': annotation, 'imported': imported,
            'output': folder / 'bridge'}


def prepare(source, **kwargs):
    return prepare_rgb_inputs(source['imported'], source['rgb'], source['annotation'], source['output'], **kwargs)


def study(root):
    entries = []; sources = []
    for index, split in enumerate(('train', 'val', 'test')):
        source = clip(root, name='new-' + split, split=split, marker=20 + index * 30)
        prepare(source); sources.append(source)
        entry = {'sequence_id': 'new-' + split, 'scene_family_id': 'new-' + split + '-family', 'split': split}
        for key, path in [('sequence_manifest', source['imported'] / 'sequence_manifest.json'),
                          ('ground_truth', source['imported'] / 'ground_truth.json'),
                          ('runner_manifest', source['output'] / 'runner_manifest.json')]:
            entry[key] = {'path': os.path.relpath(path, root), 'sha256': sha256_file(path)}
        entries.append(entry)
    path = root / 'study.json'
    write(path, {'schema_version': 1, 'kind': 'point4d_study_split_manifest', 'sequences': entries})
    return path, sources


class InputBridgeTest(unittest.TestCase):
    def test_runner_roundtrip_preserves_source_frames_pixels_ids_and_processed_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = clip(Path(directory), stride=2)
            original = {name: (source['imported'] / name).read_bytes() for name in ('sequence_manifest.json', 'ground_truth.json', 'occlusion_note.json')}
            receipt = prepare(source)
            manifest = json.loads(original['sequence_manifest.json'])
            images, uv, ids, frames, info = load_inputs(source['output'] / 'runner_manifest.json')
            self.assertEqual(frames.tolist(), [0, 2, 4])
            self.assertEqual(ids.tolist(), [query['query_id'] for query in manifest['queries']])
            np.testing.assert_array_equal(uv, np.asarray([query['pixel_xy'] for query in manifest['queries']], np.float32))
            self.assertEqual(images.shape, (3, 294, 518, 3))
            self.assertEqual(receipt['processed_images_sha256'], info['processed_images_sha256'])
            self.assertEqual(receipt['source_rgb_identity_sha256'], identity_hash(receipt['selected_rgb_files']))
            self.assertFalse(receipt['final_study_ready'])
            self.assertEqual(receipt['status'], 'prepared_inputs_pending_study_freeze')
            self.assertEqual(original, {name: (source['imported'] / name).read_bytes() for name in original})

    def test_annotation_hash_mismatch_fails_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = clip(Path(directory))
            with source['annotation'].open('ab') as stream: stream.write(b'changed bytes')
            with self.assertRaisesRegex(ValueError, 'annotation SHA256'): prepare(source)
            self.assertFalse(source['output'].exists())

    def test_query_pixel_or_ground_truth_edits_do_not_become_runner_inputs(self):
        for change in ('pixel', 'query_order', 'trajectory'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                source = clip(Path(directory))
                name = 'sequence_manifest.json' if change == 'pixel' else 'ground_truth.json'
                path = source['imported'] / name; raw = json.loads(path.read_text())
                if change == 'pixel': raw['queries'][0]['pixel_xy'][0] += 10
                elif change == 'query_order': raw['query_ids'].reverse()
                else: raw['trajectories'][1][0][0] += .5
                write(path, raw)
                with self.assertRaises(ValueError): prepare(source)
                self.assertFalse(source['output'].exists())

    def test_missing_shifted_unreadable_or_wrong_size_rgb_is_rejected(self):
        for change in ('missing', 'unreadable', 'dimensions', 'extra_prefix'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                source = clip(Path(directory)); path = source['rgb'] / 'rgb_00002.png'
                if change == 'missing': path.unlink()
                elif change == 'unreadable': path.write_bytes(b'not image bytes')
                elif change == 'dimensions': cv2.imwrite(str(path), np.zeros((21, 30, 3), np.uint8))
                else: cv2.imwrite(str(source['rgb'] / '0-unrelated.png'), np.zeros((*HW, 3), np.uint8))
                with self.assertRaises(ValueError): prepare(source)
                self.assertFalse(source['output'].exists())

    def test_unverified_or_initial_only_calibration_needs_explicit_diagnostic_opt_in(self):
        for options in ({'calibrated': False}, {'source_coordinates': 'frame0_camera'}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                source = clip(Path(directory), **options)
                with self.assertRaisesRegex(ValueError, 'verified initial/all-applicable projection'): prepare(source)
                receipt = prepare(source, diagnostic_only=True)
                self.assertEqual(receipt['status'], 'diagnostic_only')
                self.assertEqual(receipt['projection_status'], 'unverified')
                self.assertFalse(receipt['final_study_ready'])

    def test_existing_output_is_untouched_even_with_missing_source_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source = clip(Path(directory)); prepare(source)
            before = {path.name: path.read_bytes() for path in source['output'].iterdir()}
            source['annotation'].unlink()
            with self.assertRaises(FileExistsError): prepare(source)
            self.assertEqual(before, {path.name: path.read_bytes() for path in source['output'].iterdir()})

    def test_dangling_output_symlink_cannot_be_resolved_into_a_new_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            source = clip(Path(directory)); target = source['folder'] / 'must-not-create'
            source['output'].symlink_to(target)
            with self.assertRaises(FileExistsError): prepare(source)
            self.assertTrue(source['output'].is_symlink())
            self.assertFalse(target.exists())

    def test_all_three_scene_family_disjoint_splits_and_frozen_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, sources = study(root)
            receipt = validate_study_declaration(path)
            self.assertEqual(receipt['validation']['split_families'], {split: ['new-' + split + '-family'] for split in ('train', 'val', 'test')})
            self.assertFalse(receipt['validation']['gpu_ready'])
            self.assertFalse(receipt['validation']['rgb_bytes_revalidated'])
            self.assertTrue(all(Path(entry['resolved_paths']['runner_manifest']).is_file() for entry in receipt['sequences']))
            gt = sources[1]['imported'] / 'ground_truth.json'
            gt.write_text(gt.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'artifact SHA256'): validate_study_declaration(path)

    def test_cross_split_family_alias_is_rejected_even_with_updated_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, sources = study(root); raw = json.loads(path.read_text())
            entry = raw['sequences'][1]; entry['scene_family_id'] = raw['sequences'][0]['scene_family_id']
            mpath = root / entry['sequence_manifest']['path']; manifest = json.loads(mpath.read_text())
            manifest['scene_family_id'] = entry['scene_family_id']; write(mpath, manifest)
            entry['sequence_manifest']['sha256'] = sha256_file(mpath)
            rpath = root / entry['runner_manifest']['path']; runner = json.loads(rpath.read_text())
            runner['input_bridge']['sequence_manifest_sha256'] = entry['sequence_manifest']['sha256']; write(rpath, runner)
            entry['runner_manifest']['sha256'] = sha256_file(rpath); write(path, raw)
            with self.assertRaisesRegex(ValueError, 'cross splits'): validate_study_declaration(path)

    def test_pilot_families_cannot_enter_any_new_study_split(self):
        for split in ('train', 'val', 'test'):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); path, sources = study(root); raw = json.loads(path.read_text())
                entry = next(entry for entry in raw['sequences'] if entry['split'] == split)
                entry['scene_family_id'] = 'pointodyssey-r4_new_f'
                mpath = root / entry['sequence_manifest']['path']; m = json.loads(mpath.read_text()); m['scene_family_id'] = entry['scene_family_id']; write(mpath, m)
                entry['sequence_manifest']['sha256'] = sha256_file(mpath); write(path, raw)
                with self.assertRaisesRegex(ValueError, 'pilot families'): validate_study_declaration(path)

    def test_missing_split_or_diagnostic_runner_cannot_claim_study_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, _ = study(root); raw = json.loads(path.read_text())
            complete = copy.deepcopy(raw); raw['sequences'].pop(); write(path, raw)
            with self.assertRaisesRegex(ValueError, 'all train/val/test'): validate_study_declaration(path)
            raw = complete; entry = raw['sequences'][1]
            rpath = root / entry['runner_manifest']['path']; runner = json.loads(rpath.read_text())
            runner['input_bridge']['diagnostic_only'] = True; write(rpath, runner)
            entry['runner_manifest']['sha256'] = sha256_file(rpath); write(path, raw)
            with self.assertRaisesRegex(ValueError, 'diagnostic/unverified'): validate_study_declaration(path)

    def test_mutated_query_pixels_cannot_keep_old_frozen_query_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, _ = study(root); raw = json.loads(path.read_text())
            entry = raw['sequences'][1]
            mpath = root / entry['sequence_manifest']['path']; manifest = json.loads(mpath.read_text())
            manifest['queries'][0]['pixel_xy'][0] += 1.; write(mpath, manifest)
            entry['sequence_manifest']['sha256'] = sha256_file(mpath)
            rpath = root / entry['runner_manifest']['path']; runner = json.loads(rpath.read_text())
            runner['queries']['uv'][0][0] += 1.
            runner['input_bridge']['sequence_manifest_sha256'] = entry['sequence_manifest']['sha256']; write(rpath, runner)
            entry['runner_manifest']['sha256'] = sha256_file(rpath); write(path, raw)
            with self.assertRaisesRegex(ValueError, 'query identity hashes'): validate_study_declaration(path)

    def test_cli_prepare_and_study_receipt_have_new_only_output_guards(self):
        module_spec = importlib.util.spec_from_file_location('bridge_cli', ROOT / 'scripts/prepare_pointodyssey_inputs.py')
        cli = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = clip(root)
            args = ['prepare', '--imported-dir', str(source['imported']), '--rgb-dir', str(source['rgb']),
                    '--annotation', str(source['annotation']), '--out', str(source['output'])]
            cli.main(args)
            with self.assertRaises(FileExistsError): cli.main(args)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, _ = study(root)
            args = ['validate-study', '--study', str(path), '--out', str(root / 'verification.json')]
            cli.main(args); before = (root / 'verification.json').read_bytes()
            with self.assertRaises(FileExistsError): cli.main(args)
            self.assertEqual(before, (root / 'verification.json').read_bytes())


if __name__ == '__main__': unittest.main()


def test_failed_test_projection_can_only_make_flagged_diagnostic_inputs(tmp_path):
    import pytest
    source=clip(tmp_path,split='test')
    with np.load(source['annotation']) as a:data={k:a[k].copy() for k in a.files}
    data['trajs_2d'][1:,:,0]+=3
    np.savez(source['annotation'],**data)
    source['imported']=source['folder']/'diagnostic-imported'
    write_manifest_dir(source['annotation'],source['imported'],'new-scene','new-scene-family','test',
        source_image_hw=HW,max_points=2,lengths=(32,48,64),diagnostic_projection=True)
    with pytest.raises(ValueError,match='diagnostic-only opt-in'):
        prepare(source)
    receipt=prepare(source,diagnostic_only=True)
    assert receipt['diagnostic_only'] and receipt['projection_status']=='unverified'
    assert receipt['projection_validation']['status']=='failed'
    assert receipt['projection_validation']['tolerance_p95_pixels']==2
    assert receipt['status']=='diagnostic_only' and not receipt['final_study_ready']
    _,_,_,_,info=load_inputs(source['output']/'runner_manifest.json')
    assert info['spec']['purpose']=='diagnostic_only'
