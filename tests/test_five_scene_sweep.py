"""CPU-only checks; do not claim these as real GPU validation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('five_scene_sweep', ROOT / 'scripts/run_five_scene_sweep.py')
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def cohort(tmp_path):
    p = tmp_path / 'cohort.json'
    p.write_text(json.dumps({'kind': 'five_scene_fixed_context_validation',
        'lengths': [32, 48, 64, 80, 96, 128], 'frames_per_scene': 1000,
        'clips': [{'key': f's{i}', 'scene_family': f'family{i}'} for i in range(5)]}))
    return p


def test_five_scenes_six_lengths_ninety_measurements(tmp_path, monkeypatch):
    p = cohort(tmp_path)
    out = tmp_path / 'plan'
    monkeypatch.setattr(sys, 'argv', ['sweep', '--cohort', str(p), '--output', str(out)])
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('Plan launched process'))
    assert sweep.main() == 0
    plan = json.loads((out / 'sweep.json').read_text())
    assert len(plan['jobs']) == 30
    assert plan['measured_runs_if_all_fit'] == 90
    assert plan['frames_per_scene'] == 1000


def test_gpu_assignment_preserves_all_lengths_and_clip_failure(tmp_path, monkeypatch):
    p = cohort(tmp_path)
    out = tmp_path / 'gpu0'
    monkeypatch.setattr(sys, 'argv', ['sweep', '--cohort', str(p), '--output', str(out),
                                    '--clips', 's0', 's4', '--execute'])
    calls = []
    def run(argv, **kwargs):
        clip = argv[argv.index('--clip') + 1]
        length = int(argv[argv.index('--length') + 1])
        destination = Path(argv[argv.index('--output') + 1]); destination.mkdir()
        calls.append((clip, length))
        status = 'oom' if (clip, length) == ('s0', 80) else 'completed'
        (destination / 'run.json').write_text(json.dumps({'status': status}))
        return subprocess.CompletedProcess(argv, 2 if status == 'oom' else 0)
    monkeypatch.setattr(subprocess, 'run', run)
    assert sweep.main() == 2
    assert ('s0', 96) not in calls and ('s0', 128) not in calls
    assert [n for c, n in calls if c == 's4'] == [32, 48, 64, 80, 96, 128]
    assert all(c in ('s0', 's4') for c, n in calls)


def test_duplicate_family_rejected(tmp_path):
    p = cohort(tmp_path); d = json.loads(p.read_text())
    d['clips'][1]['scene_family'] = 'family0'; p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='unique'): sweep.load_cohort(p)


def test_longer_input_schedule_and_shape_checked():
    from adaptive_point4d.inputs import fixed_windows
    for length in sweep.LENGTHS:
        cost = {'encoder_calls': fixed_windows(1000, length, 8)}
        sweep.validate_prediction(np.zeros((1000,32,3)), np.zeros((1000,32)), cost, length, 1000)
        with pytest.raises(ValueError, match='shape'):
            sweep.validate_prediction(np.zeros((200,32,3)), np.zeros((200,32)), cost, length, 1000)


def test_initial_projection_filter_is_opt_in_and_bridge_recomputes_it(tmp_path):
    from adaptive_point4d.pointodyssey import write_manifest_dir
    from adaptive_point4d.input_bridge import prepare_rgb_inputs
    import cv2
    xyz=np.zeros((3,3,3));xyz[...,2]=2
    xyz[:,0,0]=[0,.5,1]  # Highest-motion point has a bad initialization label.
    xyz[:,1,0]=[.1,.2,.3];xyz[:,2,0]=[-.1,-.2,-.3]
    K=np.array([[20.,0,15],[0,20,10],[0,0,1]])
    projected=xyz@K.T;uv=projected[...,:2]/projected[...,2:]
    uv[0,0,0]+=3
    annotation=tmp_path/'anno.npz'
    np.savez(annotation,trajs_3d=xyz,trajs_2d=uv,visibs=np.ones((3,3),bool),
             valids=np.ones((3,3),bool),extrinsics=np.broadcast_to(np.eye(4),(3,4,4)),intrinsics=K)
    rgb=tmp_path/'rgbs';rgb.mkdir()
    for i in range(3): cv2.imwrite(str(rgb/f'rgb_{i:05d}.png'),np.zeros((20,30,3),np.uint8))
    with pytest.raises(ValueError,match='Initial query registration'):
        write_manifest_dir(annotation,tmp_path/'old','new-seq','new-family','val',
                           max_points=2,source_image_hw=(20,30),lengths=(32,48,64))
    imported=tmp_path/'filtered'
    write_manifest_dir(annotation,imported,'new-seq','new-family','val',max_points=2,
                       source_image_hw=(20,30),lengths=(32,48,64),initial_projection_filter=True)
    note=json.loads((imported/'occlusion_note.json').read_text())
    assert note['annotation_point_indices']==[1,2]
    assert note['initial_projection_rejected_count']==1
    receipt=prepare_rgb_inputs(imported,rgb,annotation,tmp_path/'bridge')
    assert receipt['projection_status']=='passed'
    note['initial_projection_rejected_count']=0
    (imported/'occlusion_note.json').write_text(json.dumps(note))
    with pytest.raises(ValueError,match='initial eligibility'):
        prepare_rgb_inputs(imported,rgb,annotation,tmp_path/'tampered')


def test_initial_spatial_selection_does_not_rank_future_motion(tmp_path):
    from adaptive_point4d.pointodyssey import build_manifest_from_annotation
    xyz=np.zeros((3,9,3));xyz[...,2]=2
    xyz[:,:,0]=np.linspace(-.8,.8,9)
    K=np.array([[20.,0,15],[0,20,10],[0,0,1]])
    def build(name, positions):
        projected=positions@K.T;uv=projected[...,:2]/projected[...,2:]
        p=tmp_path/name
        np.savez(p,trajs_3d=positions,trajs_2d=uv,visibs=np.ones((3,9),bool),
                 valids=np.ones((3,9),bool),extrinsics=np.broadcast_to(np.eye(4),(3,4,4)),intrinsics=K)
        return build_manifest_from_annotation(p,'new','family','val',max_points=3,
            source_image_hw=(20,30),lengths=(32,48,64),initial_projection_filter=True,
            point_selection_strategy='initial_spatial')[2]['annotation_point_indices']
    before=build('before.npz',xyz)
    xyz[1:,1,0]=1000
    assert build('after.npz',xyz)==before
    assert before==[4,0,8]
