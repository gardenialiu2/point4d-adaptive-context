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
