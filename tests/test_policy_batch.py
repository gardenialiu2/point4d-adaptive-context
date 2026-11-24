"""Prepare actual importer/loader artifacts into commands, without execution."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from adaptive_point4d.input_bridge import prepare_rgb_inputs
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.measurement_provenance import file_sha256
from adaptive_point4d.pointodyssey import write_manifest_dir
from adaptive_point4d.policy_batch import freeze_study_from_bridges, prepare_policy_batch

ROOT = Path(__file__).resolve().parents[1]


def study_fixture(folder, lengths=(32,48,64), frame_count=120):
    study = {'schema_version': 1, 'kind': 'point4d_study_split_manifest', 'sequences': []}
    for number, split in enumerate(('train', 'val', 'test')):
        source = folder / split
        rgb = source / 'rgbs'
        rgb.mkdir(parents=True)
        xyz = np.zeros((frame_count, 2, 3))
        xyz[..., 2] = 2.
        xyz[:, 0, 0] = np.arange(frame_count) * .0001
        xyz[:, 1, 1] = np.arange(frame_count) * .0002
        K = np.asarray([[30., 0., 30.], [0., 30., 20.], [0., 0., 1.]])
        uv = (xyz @ K.T)[..., :2] / xyz[..., 2:]
        annotation = source / 'anno.npz'
        np.savez(annotation, trajs_3d=xyz, trajs_2d=uv, valids=np.ones((frame_count, 2), bool),
                 visibs=np.ones((frame_count, 2), bool), intrinsics=K, extrinsics=np.eye(4))
        for frame in range(frame_count):
            assert cv2.imwrite(str(rgb / f'rgb_{frame:05d}.jpg'),
                               np.full((40, 60, 3), (number * 30 + frame % 20), np.uint8))
        imported, bridged = source / 'imported', source / 'bridged'
        write_manifest_dir(annotation, imported, split + '-sequence', split + '-family', split,
                           lengths=lengths, max_frames=frame_count)
        prepare_rgb_inputs(imported, rgb, annotation, bridged)
        row = {'sequence_id': split + '-sequence', 'scene_family_id': split + '-family', 'split': split}
        for key, path in {'sequence_manifest': imported / 'sequence_manifest.json',
                          'runner_manifest': bridged / 'runner_manifest.json',
                          'ground_truth': imported / 'ground_truth.json'}.items():
            row[key] = {'path': os.path.relpath(path, folder), 'sha256': file_sha256(path)}
        study['sequences'].append(row)
    path = folder / 'study.json'
    path.write_text(json.dumps(study))
    return path


@pytest.fixture(scope='module')
def frozen_study(tmp_path_factory):
    return study_fixture(tmp_path_factory.mktemp('batch-fixture'))


def prepare(study, output, **kwargs):
    return prepare_policy_batch(study, ROOT / 'configs/policy_measurement_protocol.json',
                                kwargs.pop('candidates', ROOT / 'configs/policy_batch_candidates.json'),
                                output, output.parent / (output.name + '-future-runs'), **kwargs)


def test_preparer_roundtrips_gate_inputs_and_keeps_test_unscored(frozen_study, tmp_path):
    out = tmp_path / 'prepared'
    receipt = prepare(frozen_study, out)
    assert receipt['status'] == 'prepared_no_execution'
    assert receipt['measurement_jobs'] == receipt['warmup_rollouts'] == 15
    assert receipt['gates'] == 1 and receipt['confidence_policy_still_required']
    assert not (tmp_path / 'prepared-future-runs').exists()
    commands = json.loads((out / 'commands.json').read_text())
    assert not commands['paid_session_authorized'] and not commands['commands_executed']
    assert {job['sequence_id'] for job in commands['jobs']} == {'val-sequence'}
    assert {job['repeat_id'] for job in commands['jobs']} == {0, 1, 2}
    gate = out / 'gate-inputs/val-sequence'
    images, uv, ids, frames, info = load_inputs(gate / 'input.json')
    assert len(images) == len(frames) == 120 and len(ids) == 2
    sequence = json.loads((gate / 'sequence.json').read_text())
    assert sequence['frame_ids'] == frames.tolist()
    assert sequence['manifest_version'] == '0.2'
    configs = json.loads((out / 'validation-plan.json').read_text())['configs']
    assert len(configs) == 5 and all(len(c['config_sha256']) == 64 for c in configs)
    before = (out / 'commands.json').read_bytes()
    with pytest.raises(FileExistsError):
        prepare(frozen_study, out)
    assert (out / 'commands.json').read_bytes() == before


def test_measurement_order_is_predeclared_and_reproducible(frozen_study, tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    prepare(frozen_study, a, order_seed=7)
    prepare(frozen_study, b, order_seed=7)
    key = lambda p: [(j['sequence_id'], j['config_id'], j['repeat_id'])
                     for j in json.loads((p / 'commands.json').read_text())['jobs']]
    assert key(a) == key(b)
    assert len(set(key(a))) == 15


def test_missing_reference_and_scripted_policies_fail_before_output(frozen_study, tmp_path):
    for policy in ('fixed_32', 'verification_extend'):
        candidates = tmp_path / (policy + '.json')
        candidates.write_text(json.dumps({'schema_version': 1, 'kind': 'policy_batch_candidates_v1',
                                          'configs': [{'config_id': 'only', 'policy_name': policy}]}))
        out = tmp_path / (policy + '-prepared')
        with pytest.raises(ValueError):
            prepare(frozen_study, out, candidates=candidates)
        assert not out.exists()


def test_freezer_derives_actual_refs_and_rejects_incomplete_split_declaration(frozen_study, tmp_path):
    root = frozen_study.parent
    directories = [root / split / 'bridged' for split in ('train', 'val', 'test')]
    output = tmp_path / 'frozen.json'
    summary = freeze_study_from_bridges(directories, output)
    assert summary['split_families'] == {s: [s + '-family'] for s in ('train', 'val', 'test')}
    assert not summary['gpu_ready'] and not summary['rgb_bytes_revalidated']
    contents = output.read_bytes()
    with pytest.raises(FileExistsError):
        freeze_study_from_bridges(directories, output)
    assert output.read_bytes() == contents
    incomplete = tmp_path / 'incomplete.json'
    with pytest.raises(ValueError, match='all train/val/test'):
        freeze_study_from_bridges(directories[:2], incomplete)
    assert not incomplete.exists()


def test_confidence_override_must_match_frozen_config_before_output(frozen_study, tmp_path):
    settings = json.loads((ROOT / 'configs/policy_defaults.json').read_text())
    settings['threshold_tuned'] = True
    (tmp_path / 'tuned.json').write_text(json.dumps(settings))
    candidates = json.loads((ROOT / 'configs/policy_batch_candidates.json').read_text())
    candidates['configs'].append({'config_id': 'confidence', 'policy_name': 'confidence_direct',
                                   'policy_config_path': 'tuned.json', 'threshold': .9})
    path = tmp_path / 'candidates.json'
    path.write_text(json.dumps(candidates))
    out = tmp_path / 'bad-override'
    with pytest.raises(ValueError, match='override differs'):
        prepare(frozen_study, out, candidates=path)
    assert not out.exists()


def test_dangling_output_links_cannot_redirect_plans_or_frozen_studies(tmp_path):
    link, target = tmp_path / 'link', tmp_path / 'target'
    link.symlink_to(target)
    with pytest.raises(FileExistsError):
        freeze_study_from_bridges([], link)
    with pytest.raises(FileExistsError):
        prepare(tmp_path / 'missing-study', link)
    other = tmp_path / 'other-output'
    with pytest.raises(FileExistsError):
        prepare_policy_batch(tmp_path / 'missing', tmp_path / 'missing', tmp_path / 'missing', other, link)
    assert link.is_symlink() and not target.exists() and not other.exists()
