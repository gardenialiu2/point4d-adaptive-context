"""CPU integration across collector export, training CLI and tracker inference.

All tracks and targets here are deliberately synthetic, never research evidence.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import test_scheduler_labels as fixtures
from test_handoff import session
from adaptive_point4d.contracts import SIX_WAY_LENGTHS
from adaptive_point4d.runner import run_policy_session
from adaptive_point4d.scheduler import feature_matrix, load_model
from adaptive_point4d.scheduler_validation import prepare_candidates

ROOT = Path(__file__).resolve().parents[1]


def cli(script, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / script), *map(str, args)],
        capture_output=True, text=True, cwd=ROOT,
    )


def test_export_train_and_run_all_four_models(tmp_path, monkeypatch):
    # Bias makes candidate trajectories distinct. Constructed annotations pick
    # different winners, exercising the evidence gate without bypassing it.
    backend = fixtures.SyntheticBackend
    monkeypatch.setattr(fixtures, 'SyntheticBackend', lambda: backend(bias=0.001))
    jobs, families = [], {'train': [], 'val': []}
    for split in families:
        for winner in (32, 128):
            family = f'synthetic-{split}-{winner}'
            spec, job = fixtures.fixture(tmp_path / family, split=split,
                                         family=family, lengths=SIX_WAY_LENGTHS)
            branch = json.loads((Path(job['output']) / f'branch_{winner}' / 'chunk_result.json').read_text())
            gt_path = Path(job['ground_truth'])
            gt = json.loads(gt_path.read_text())
            for frame, position in zip(branch['frame_ids'], branch['trajectories_global']):
                gt['trajectories'][gt['frame_ids'].index(frame)] = position
            gt_path.write_text(json.dumps(gt))
            families[split].append(family)
            jobs.append(job)
    declaration = tmp_path / 'declaration.json'
    declaration.write_text(json.dumps({'families': families, 'jobs': jobs}))
    rows_path = tmp_path / 'rows.json'
    exported = cli('export_scheduler_labels.py', '--declaration', declaration,
                   '--out', rows_path, '--synthetic')
    assert exported.returncode == 0, exported.stderr
    payload = json.loads(rows_path.read_text())
    assert payload['measured'] is False and not payload['failures']
    # The deployed protocol uses only causal previous-accepted features.
    payload['rows'] = [r for r in payload['rows'] if r['availability'] == 'previous_accepted']
    assert len(payload['rows']) == 4
    assert {min(SIX_WAY_LENGTHS, key=lambda n: r[f'error_{n}']) for r in payload['rows']} == {32, 128}
    rows_path.write_text(json.dumps(payload))
    out = tmp_path / 'trained'
    trained = cli('train_scheduler.py', '--rows', rows_path, '--out', out,
                  '--lambda', 0, '--steps', 5)
    assert trained.returncode == 0, trained.stderr
    checkpoint = out / 'previous_accepted' / 'scheduler.json'
    saved = json.loads(checkpoint.read_text())
    assert saved['measured'] is False and saved['evidence_gate'] == 'passed'
    assert saved['lengths'] == list(SIX_WAY_LENGTHS)
    assert set(saved['models']) == {'linear', 'mlp', 'history_mlp', 'history_tree'}
    assert saved['selected_model'] is None
    candidate_dir = tmp_path / 'candidates'
    prepare_candidates(rows_path, checkpoint, candidate_dir, synthetic=True)
    for model in saved['models'].values():
        predictions = load_model(model).predict(feature_matrix(payload['rows'], model['history']))
        assert predictions.shape == (4, 6) and np.isfinite(predictions).all()

    # Once trained, inference must not read the labels or any annotations.
    forbidden = {Path(j['ground_truth']).resolve() for j in jobs} | {rows_path.resolve()}
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.resolve() not in forbidden, 'inference accessed labels or ground truth'
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded_open)
    for model_name in saved['models']:
        config = candidate_dir / f'{model_name}_lambda_0.json'
        run = run_policy_session(session(len(spec.frame_ids)), spec,
                                 np.asarray(spec.frame_ids), 'learned_direct', config_path=config)
        actions = [record['decision']['action'] for record in run.decisions]
        assert actions[0] == 48 and len(actions) > 1
        assert set(actions) <= set(SIX_WAY_LENGTHS)
        assert run.snapshot.end_frame == len(spec.frame_ids) - 1
        assert run.result.result_version == '0.3'
        assert run.result.costs.measured is False


def test_training_cli_rejects_test_rows(tmp_path):
    payload = json.loads((ROOT / 'fixtures/scheduler/synthetic_rows.json').read_text())
    payload['rows'][0]['split'] = 'test'
    rows = tmp_path / 'rows.json'
    rows.write_text(json.dumps(payload))
    out = tmp_path / 'models'
    result = cli('train_scheduler.py', '--rows', rows, '--out', out, '--lambda', 0)
    assert result.returncode == 2
    assert 'test rows' in result.stderr
    assert not out.exists()
