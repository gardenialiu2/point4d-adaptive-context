"""Synthetic CPU checks only: these fixtures are not Point4D measurements."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from adaptive_point4d.measurement_provenance import load_measurement_protocol
from adaptive_point4d.single_pass_evaluation import choose_saved, select_single_pass

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('single_pass_prep', ROOT / 'scripts/prepare_single_pass_resume.py')
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)


def row(config, scene, *, started='2026-01-01T00:00:00Z', runtime=9., epe=.2):
    return {'fixture_origin': 'synthetic_cpu_only', 'config_id': config, 'sequence_id': scene,
            'scene_family_id': scene + '-family', 'split': 'val', 'measured': True,
            'raw_journal_audited': True, 'score_recomputed': True,
            'hardware': {'gpu_uuid': 'SYNTHETIC-A', 'gpu_name': 'CPU FIXTURE ONLY'},
            'core_source_sha256': 'a' * 64, 'checkpoint_sha256': 'b' * 64,
            'scoring_protocol_sha256': 'c' * 64, 'input_signature': scene,
            'input_hashes': {'fixture': scene}, 'warmup_runs': 1, 'seed': 0,
            'runtime_scope': 'full_policy_execution_wall', 'runtime_s': runtime,
            'policy_signature': config, 'n_scored_valid_observations': 10,
            'epe_m': epe, 'peak_memory_gib': 1., 'started_utc': started,
            'provenance': {'run_sha256': config + scene + started}}


def pairs():
    return [{'candidate': row('candidate-' + str(i), scene),
             'reference': row('fixed_48', scene, runtime=10.)}
            for i in range(20) for scene in ('val-a', 'val-b')]


def test_explicit_single_pass_protocol_does_not_relax_legacy_protocol():
    lean = load_measurement_protocol(ROOT / 'configs/policy_measurement_single_pass.json')
    assert lean['repeat_seeds'] == [0] and lean['warmup_runs'] == 0
    old = json.loads((ROOT / 'configs/policy_measurement_protocol.json').read_text())
    assert load_measurement_protocol(old) == old
    for bad in ({**old, 'warmup_runs': 0}, {**lean, 'repeat_seeds': [0, 0]}, {**lean, 'warmup_runs': 1}):
        with pytest.raises(ValueError):
            load_measurement_protocol(bad)


def test_saved_choice_uses_start_order_not_lowest_error_time_or_repeat():
    early = row('candidate-0', 'val-a', runtime=100., epe=99.)
    later = row('candidate-0', 'val-a', started='2026-01-02T00:00:00Z', runtime=1., epe=0.)
    selected, missing = choose_saved([later, early, row('fixed_48', 'val-a')], ['candidate-0'], ['val-a'])
    assert not missing and selected[0]['candidate'] == early


@pytest.mark.parametrize('field,value', [('warmup_runs', 0), ('input_signature', 'different'),
                                         ('checkpoint_sha256', 'd' * 64)])
def test_saved_candidate_needs_matching_reference(field, value):
    candidate, reference = row('candidate-0', 'val-a'), row('fixed_48', 'val-a')
    reference[field] = value
    selected, missing = choose_saved([candidate, reference], ['candidate-0'], ['val-a'])
    assert not selected and len(missing) == 1


def test_single_pass_freeze_sums_paired_video_times_and_ignores_memory():
    grid = pairs()
    # A different GPU on the second video is explicit, with its own paired ref.
    for pair in grid:
        if pair['candidate']['sequence_id'] == 'val-b':
            for r in pair.values():
                r['hardware']['gpu_uuid'] = 'SYNTHETIC-B'
                r['runtime_s'] *= 2
        pair['candidate']['peak_memory_gib'] = 500.
    result = select_single_pass(grid, ['candidate-' + str(i) for i in range(20)], ['val-a', 'val-b'])
    assert result['selections'][0]['chosen_config_id'] == 'candidate-0'
    assert result['validation_table'][0]['total_runtime_s'] == 27.
    assert result['validation_table'][0]['matched_fixed48_total_runtime_s'] == 30.
    assert result['memory_role'] == 'reporting_only' and not result['test_data_used']
    with pytest.raises(ValueError, match='Incomplete'):
        select_single_pass(grid[:-1], ['candidate-' + str(i) for i in range(20)], ['val-a', 'val-b'])


@pytest.mark.parametrize('mutation', ['test', 'unmeasured', 'wrong_gpu', 'wrong_warmup', 'duplicate'])
def test_single_pass_selection_refuses_leakage_and_unmatched_rows(mutation):
    grid = pairs()
    if mutation == 'test': grid[0]['candidate']['split'] = 'test'
    elif mutation == 'unmeasured': grid[0]['candidate']['measured'] = False
    elif mutation == 'wrong_gpu': grid[0]['reference']['hardware']['gpu_uuid'] = 'OTHER'
    elif mutation == 'wrong_warmup': grid[0]['reference']['warmup_runs'] = 0
    else: grid.append(copy.deepcopy(grid[0]))
    with pytest.raises(ValueError):
        select_single_pass(grid, ['candidate-' + str(i) for i in range(20)], ['val-a', 'val-b'])


def test_real_producer_cpu_boundary_executes_no_full_video_warmup(tmp_path):
    from test_validation_artifacts import fixture, produce, source_stamp, CPUOnlyCUDABoundary
    plan, _, sources = fixture(tmp_path, candidates=('fixed_48',))
    protocol = tmp_path / 'single.json'
    protocol.write_text((ROOT / 'configs/policy_measurement_single_pass.json').read_text())
    val = sources[1]
    output = tmp_path / 'single-measurement'
    produce(output, val['output'] / 'runner_manifest.json', val['imported'] / 'sequence_manifest.json',
            protocol, 'fixed_48', 0, 'fixed_48', source_stamp())
    run = json.loads((output / 'run.json').read_text())
    assert run['status'] == 'completed' and run['warmup_records'] == [] and run['warmup_runs'] == 0
    assert not list(output.glob('warmup-*'))
    assert CPUOnlyCUDABoundary.construction_count == 2  # Probe + one measured session.


def test_resume_plan_enforces_scene_family_isolation_and_only_missing_jobs():
    configs = [{'config_id': 'candidate-' + str(i)} for i in range(20)] + [{'config_id': 'fixed_48'}]
    study = {'sequences': [{'sequence_id': s, 'scene_family_id': s + '-family', 'split': 'val'} for s in ('val-a', 'val-b')]}
    resume = PREP.plan_resume({'records': [], 'failed_attempts': []}, {'configs': configs}, study)
    assert resume['new_validation_runs'] == 42 and resume['final_test_runs_if_primary_eligible'] == 6
    assert resume['automatic_repeats'] == resume['full_video_warmups_for_new_runs'] == 0
    study['sequences'].append({'sequence_id': 'test', 'scene_family_id': 'val-a-family', 'split': 'test'})
    with pytest.raises(ValueError, match='families cross'):
        PREP.plan_resume({'records': [], 'failed_attempts': []}, {'configs': configs}, study)


def test_failed_single_attempt_is_reported_infeasible_without_repeating():
    grid = pairs()
    missing = grid.pop(0)['candidate']
    failed = {'config_id': missing['config_id'], 'sequence_id': missing['sequence_id'],
              'split': 'val', 'attempt_verified': True, 'error': 'SYNTHETIC CUDA failure'}
    result = select_single_pass(grid, ['candidate-' + str(i) for i in range(20)], ['val-a', 'val-b'],
                                failed_attempts=[failed])
    assert result['validation_table'][0]['feasible'] is False
    assert result['selections'][0]['chosen_config_id'] == 'candidate-1'


def test_matched_pairs_cannot_change_query_cohort_between_settings():
    grid = pairs()
    for record in grid[2].values():
        record['input_signature'] = 'DIFFERENT-SYNTHETIC-QUERIES'
    with pytest.raises(ValueError, match='identical frames/queries'):
        select_single_pass(grid, ['candidate-' + str(i) for i in range(20)], ['val-a', 'val-b'])


def test_test_jobs_require_freeze_and_only_include_primary_reference_once():
    resume = {'remote_root': '/SYNTHETIC-CPU-ONLY', 'config_ids': ['candidate-0']}
    frozen = {'configs': [{'config_id': c, 'effective_config': {'policy_name': c if c == 'fixed_48' else 'learned_direct'}}
                          for c in ('fixed_48', 'candidate-0')]}
    progress = {'status': 'ready', 'split': 'test', 'prepared': [
        {'sequence_id': s, 'diagnostic_only': s == 'ani12_new_f', 'runner_manifest': '/fixture/input.json',
         'sequence_manifest': '/fixture/sequence.json', 'ground_truth': '/fixture/truth.json',
         'hashes': {'runner_manifest': 'a', 'sequence_manifest': 'b', 'ground_truth': 'c'}}
        for s in ('dancingroom1_3rd2', 'seminar_g110_0315_ego1', 'ani12_new_f')]}
    selection = {'kind': 'single_pass_validation_freeze_v1', 'test_data_used': False,
                 'all_budgets_frozen_before_any_test': True, 'selections': [{'chosen_config_id': 'candidate-0'}]}
    jobs = PREP.test_jobs(resume, selection, progress, frozen)
    assert sum(len(w['jobs']) for w in jobs['workers']) == 6
    assert all({j['config_id'] for j in w['jobs']} == {'candidate-0', 'fixed_48'} for w in jobs['workers'])
    selection['all_budgets_frozen_before_any_test'] = False
    with pytest.raises(ValueError, match='before preparing test'):
        PREP.test_jobs(resume, selection, progress, frozen)


def test_worker_retains_failed_candidate_and_does_not_retry(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('single_pass_worker', ROOT / 'scripts/run_single_pass_jobs.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    calls = []
    def execute(jobs, receipts, *args):
        name = jobs[0]['config_id']; calls.append(name)
        if name == 'bad':
            receipts.mkdir(parents=True)
            (receipts / 'job-000.json').write_text(json.dumps({'job': jobs[0], 'status': 'failed',
                                                             'backup_ack': {'fixture': True}, 'error': 'fixture failure'}))
            raise RuntimeError('fixture failure')
    monkeypatch.setattr(worker.DRIVER, 'execute_with_backup_recovery', execute)
    jobs = [{'config_id': c, 'sequence_id': 'val-a'} for c in ('fixed_48', 'bad', 'good')]
    state = tmp_path / 'status.json'
    worker.execute(jobs, tmp_path / 'receipts', None, None, None, state)
    assert calls == ['fixed_48', 'bad', 'good']
    assert json.loads(state.read_text())['failed_candidates'][0]['config_id'] == 'bad'
