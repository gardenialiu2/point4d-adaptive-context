"""Bound GPU job escalation and preserve independent clip failure outcomes."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_context_sweep.py'
spec = importlib.util.spec_from_file_location('context_sweep', SCRIPT)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def test_oom_stops_larger_lengths_only_for_failed_clip(tmp_path, monkeypatch):
    out = tmp_path / 'sweep'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--execute', '--r4', '/r4', '--d78', '/d78', '--output', str(out)])
    calls = []

    def fake_run(argv, **kwargs):
        clip = argv[argv.index('--clip') + 1]
        length = int(argv[argv.index('--length') + 1])
        dest = Path(argv[argv.index('--output') + 1])
        calls.append((clip, length))
        dest.mkdir()
        status = 'oom' if (clip, length) == ('r4', 80) else 'completed'
        (dest / 'run.json').write_text(json.dumps({'status': status}))
        return subprocess.CompletedProcess(argv, 2 if status == 'oom' else 0)

    monkeypatch.setattr(subprocess, 'run', fake_run)
    assert sweep.main() == 2
    assert ('r4', 96) not in calls and ('r4', 128) not in calls
    assert ('d78', 128) in calls
    result = json.loads((out / 'sweep.json').read_text())
    assert len(result['results']) == 8
    assert result['results'][2]['status'] == 'oom'


def test_plan_never_starts_compute(tmp_path, monkeypatch):
    out = tmp_path / 'plan'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--output', str(out)])
    def forbidden(*args, **kwargs):
        raise AssertionError('Planning must never execute a job')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    assert sweep.main() == 0
    plan = json.loads((out / 'sweep.json').read_text())
    assert len(plan['jobs']) == 8
    assert plan['measured_runs_if_all_fit'] == 24
    assert plan['status'] == 'planned_not_executed'


def test_deadline_skips_jobs_instead_of_starting_them(tmp_path, monkeypatch):
    out = tmp_path / 'expired'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--execute', '--r4', '/r4', '--d78', '/d78', '--output', str(out), '--max-seconds', '1'])
    def forbidden(*args, **kwargs):
        raise AssertionError('Insufficient time must prevent GPU launch')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    assert sweep.main() == 2
    plan = json.loads((out / 'sweep.json').read_text())
    assert all(x['status'] == 'skipped_time_cap' for x in plan['results'])


def test_timeout_preserves_partial_repeats_and_stops_escalation(tmp_path, monkeypatch):
    out = tmp_path / 'timeout'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--execute', '--r4', '/r4', '--d78', '/d78', '--output', str(out)])
    calls = []

    def fake_run(argv, **kwargs):
        clip = argv[argv.index('--clip') + 1]
        length = int(argv[argv.index('--length') + 1])
        dest = Path(argv[argv.index('--output') + 1])
        calls.append((clip, length))
        dest.mkdir()
        (dest / 'run.json').write_text(json.dumps({'status': 'started', 'repetitions': [{'repeat': 0}]}))
        raise subprocess.TimeoutExpired(argv, kwargs['timeout'])

    monkeypatch.setattr(subprocess, 'run', fake_run)
    assert sweep.main() == 2
    assert calls == [('r4', 64), ('d78', 64)]
    record = json.loads((out / 'r4-fixed64/run.json').read_text())
    assert record['status'] == 'timeout'
    assert record['repetitions'] == [{'repeat': 0}]
    assert record['timeout_seconds'] > 0
    checksums = json.loads((out / 'r4-fixed64/SHA256SUMS.json').read_text())
    assert checksums['run.json'] == sweep.sha(out / 'r4-fixed64/run.json')


def test_hard_exit_cannot_remain_started(tmp_path, monkeypatch):
    out = tmp_path / 'killed'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--execute', '--r4', '/r4', '--d78', '/d78', '--output', str(out)])

    def fake_run(argv, **kwargs):
        dest = Path(argv[argv.index('--output') + 1])
        dest.mkdir()
        (dest / 'run.json').write_text('{"status":"started","repetitions":[]}')
        return subprocess.CompletedProcess(argv, -9)

    monkeypatch.setattr(subprocess, 'run', fake_run)
    assert sweep.main() == 2
    record = json.loads((out / 'r4-fixed64/run.json').read_text())
    assert record['status'] == 'worker_exit_failure'
    assert record['worker_returncode'] == -9


def test_malformed_worker_record_is_retained(tmp_path):
    (tmp_path / 'run.json').write_text('{broken')
    sweep.finalize_worker(tmp_path, {'clip': 'r4', 'length': 80}, 'failed_before_record')
    assert (tmp_path / 'run-invalid.json.txt').read_text() == '{broken'
    assert json.loads((tmp_path / 'run.json').read_text())['status'] == 'failed_before_record'


@pytest.mark.parametrize('epe,valid,missing,scale,finite', [
    (None, 6400, 0, True, True), (float('nan'), 6400, 0, True, True),
    (0.1, 0, 0, True, True), (0.1, 6400, 1, True, True),
    (0.1, 6400, 0, False, True), (0.1, 6400, 0, True, False),
])
def test_invalid_predictions_cannot_be_successful(epe, valid, missing, scale, finite):
    assert not sweep.valid_repetition({'all_finite': finite, 'score': {
        'epe': epe, 'n_valid': valid, 'n_missing_pred': missing, 'scale_defined': scale}})


def test_long_windows_are_checked_without_changing_scheduler_menu():
    from adaptive_point4d.inputs import fixed_windows
    traj, conf = np.zeros((200, 32, 3)), np.zeros((200, 32))
    for length in (64, 80, 96, 128):
        cost = {'encoder_calls': fixed_windows(200, length, 8)}
        sweep.validate_prediction(traj, conf, cost, length)
        with pytest.raises(ValueError, match='schedule'):
            sweep.validate_prediction(traj, conf, cost, length + 1)


def test_comparison_requires_same_physical_gpu(tmp_path):
    results = []
    for length, epe, gpu in [(64, 0.2, 'GPU-control'), (80, 0.1, 'GPU-control'), (96, 0.05, 'GPU-other')]:
        name = f'r4-fixed{length}'
        dest = tmp_path / name
        dest.mkdir()
        sweep.write_json(dest / 'run.json', {'hardware': {
            'gpu_uuid': gpu, 'checkpoint_sha256': sweep.CHECKPOINT_SHA256,
            'upstream_commit': 'pinned', 'torch_version': '2.6.0+cu124', 'cuda_version': '12.4'},
            'summary': {'mean_epe': epe, 'median_tracking_seconds': 20}})
        results.append({'clip': 'r4', 'length': length, 'status': 'completed', 'directory': name})
    report = sweep.comparison_report(tmp_path, results)
    assert report['results'][1]['epe_reduction_percent_vs_64'] == 50
    assert report['results'][1]['lower_mean_epe_than_64']
    assert not report['results'][2]['matched_control']
    assert 'epe_difference_vs_64_m' not in report['results'][2]
