"""Saved-artifact alignment and rejected-pass diagnostics, without real data."""
import json
import hashlib
from pathlib import Path
import runpy

import numpy as np
import pytest

from adaptive_point4d.runner import run_policy_session
from adaptive_point4d.tracking_visualization import inspect_saved_run, render_saved_run

ROOT = Path(__file__).resolve().parents[1]


def saved_run(folder, policy='verification_extend', baseline=False):
    fixtures = runpy.run_path(str(ROOT / 'tests/test_policy_execution.py'))
    manifest = fixtures['manifest'](120)
    outcome = run_policy_session(fixtures['FakeSession'](120), manifest, np.arange(120), policy)
    folder.mkdir()
    record = {'status': 'completed', 'sequence_id': manifest.sequence_id, 'costs': outcome.costs,
              'passes': outcome.passes, 'dry_run': False}
    if baseline:
        record.pop('passes')
        record['chunk_size'] = 48
        record['costs']['encoder_calls'] = [
            {'start': p.start, 'end': p.end, 'length': p.length} for p in outcome.snapshot.passes]
    (folder / 'run.json').write_text(json.dumps(record))
    (folder / 'chunk_result.json').write_text(json.dumps(outcome.result.to_dict()))
    np.savez(folder / 'tracks.npz', traj=outcome.snapshot.traj, conf=outcome.snapshot.conf,
             frame_ids=np.arange(120), model_frame_ids=np.arange(120), query_ids=outcome.result.query_ids)
    return outcome


def test_all_rejected_passes_retained_and_query_subset_is_id_based(tmp_path):
    source = tmp_path / 'run'
    outcome = saved_run(source)
    inspected = inspect_saved_run(source, max_queries=1)
    assert len(inspected['timeline']) == outcome.costs['n_passes']
    assert sum(not row['accepted'] for row in inspected['timeline']) == 2
    assert inspected['selected_columns'] == [0]
    assert inspected['timeline'][0]['requested_length'] == 48
    assert inspected['timeline'][1]['requested_length'] == 64
    assert inspected['timeline'][0]['model_start'] == inspected['timeline'][1]['model_start'] == 0


@pytest.mark.parametrize('bad', ['query_order', 'prediction', 'frame_mapping', 'accepted_ledger'])
def test_misaligned_artifacts_fail_before_creating_output(tmp_path, bad):
    source = tmp_path / 'run'
    saved_run(source)
    if bad == 'accepted_ledger':
        record = json.loads((source / 'run.json').read_text())
        record['passes'][0]['accepted'] = True
        (source / 'run.json').write_text(json.dumps(record))
    else:
        with np.load(source / 'tracks.npz', allow_pickle=False) as arrays:
            data = {k: arrays[k].copy() for k in arrays.files}
        if bad == 'query_order': data['query_ids'] = data['query_ids'][::-1]
        elif bad == 'prediction': data['traj'][0, 0, 0] += .5
        else: data['model_frame_ids'] += 1
        np.savez(source / 'tracks.npz', **data)
    out = tmp_path / 'new'
    with pytest.raises(ValueError):
        render_saved_run(source, out)
    assert not out.exists()


def test_recorded_upstream_baseline_encoder_calls_supported(tmp_path):
    source = tmp_path / 'run'
    saved_run(source, 'fixed_48', baseline=True)
    inspected = inspect_saved_run(source)
    assert len(inspected['timeline']) == 3
    assert all(row['accepted'] for row in inspected['timeline'])
    assert 'no adaptive policy' in inspected['timeline_scope']


def test_plot_receipt_is_new_only_without_ground_truth(tmp_path):
    pytest.importorskip('matplotlib')
    source = tmp_path / 'run'
    saved_run(source)
    output = tmp_path / 'plots'
    receipt = render_saved_run(source, output)
    assert not receipt['ground_truth_loaded'] and not receipt['gpu_used']
    assert not receipt['coordinates_scaled_or_aligned']
    assert receipt['files']['tracks-and-schedule.png']
    assert receipt['source_files']['tracks.npz']
    before = (output / 'inspection.json').read_bytes()
    with pytest.raises(FileExistsError):
        render_saved_run(source, output)
    assert (output / 'inspection.json').read_bytes() == before


def test_custom_config_requires_matching_policy_and_effective_hash(tmp_path):
    source = tmp_path / 'run'
    saved_run(source)
    path = source / 'run.json'
    run = json.loads(path.read_text())
    run['config_id'] = 'different-configuration'
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match='configuration'):
        inspect_saved_run(source)
    run['policy'] = 'verification_extend'
    effective = {'config_id': run['config_id'], 'policy_name': run['policy'], 'settings': {}}
    run['effective_config'] = effective
    run['config_sha256'] = hashlib.sha256(json.dumps(effective, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    path.write_text(json.dumps(run))
    assert inspect_saved_run(source)['config_id'] == 'different-configuration'
    run['policy'] = 'fixed_48'
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match='policy identities'):
        inspect_saved_run(source)


def test_dangling_output_link_is_preserved_before_any_input_access(tmp_path):
    link, target = tmp_path / 'link', tmp_path / 'target'
    link.symlink_to(target)
    with pytest.raises(FileExistsError):
        render_saved_run(tmp_path / 'missing-run', link)
    assert link.is_symlink() and not target.exists()
