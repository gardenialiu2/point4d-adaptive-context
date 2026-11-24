"""Six-way rollout protocol and validation plumbing; all data are synthetic."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from adaptive_point4d import runner
from adaptive_point4d.contracts import SIX_WAY_LENGTHS
from adaptive_point4d.measurement_provenance import build_effective_config, file_sha256, canonical_sha256
from adaptive_point4d.policies import decide, validate_sixway_config
from adaptive_point4d.scheduler import choose_runtime_length
from adaptive_point4d.scheduler_validation import training_calibration, prepare_candidates, freeze_validation_selection, validate_test_deployment
from test_learned_direct import _flat_scheduler, _manifest, _constant_chunk
from test_three_way_policy import AnalyticSession

PROTOCOL = {'schema_version': 1, 'kind': 'policy_measurement_protocol_v1',
            'repeat_seeds': [0,0,0], 'warmup_runs': 1}


def config_file(tmp_path, policy):
    config = {'low_confidence_threshold': .5, 'lower_quantile': .25,
              'validation_candidate': True, 'confidence_thresholds': [10,20,30,40,50]}
    if policy == 'learned_direct':
        checkpoint = tmp_path / 'scheduler.json'
        checkpoint.write_text(json.dumps(_flat_scheduler(96)))
        config.update(scheduler_path=str(checkpoint), model_name='linear',
                      scheduler_sha256=file_sha256(checkpoint), lambda_m_per_second=0)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    return path, config


@pytest.mark.parametrize('policy', [*(f'fixed_{n}' for n in SIX_WAY_LENGTHS),
                                   'random_sixway_direct', 'confidence_sixway_direct', 'learned_direct'])
def test_all_comparators_share_bootstrap_and_full_runner(tmp_path, policy):
    path, config = config_file(tmp_path, policy)
    manifest = _manifest(350)
    runs = [runner.run_policy_session(AnalyticSession(350), manifest, np.asarray(manifest.frame_ids),
                                     policy, config_path=path, seed=12) for _ in range(2)]
    actions = [[d['decision']['action'] for d in r.decisions] for r in runs]
    assert actions[0] == actions[1]
    assert actions[0][0] == 48
    assert set(actions[0]) <= set(SIX_WAY_LENGTHS)
    if policy.startswith('fixed_'):
        assert set(actions[0][1:]) == {int(policy.split('_')[1])}
    assert all(r.snapshot.end_frame == 349 for r in runs)
    effective = build_effective_config('unit', policy, config, PROTOCOL, '0.3')
    assert effective['policy_contract']['candidate_lengths'] == list(SIX_WAY_LENGTHS)


def test_runtime_penalty_changes_action_and_memory_does_not():
    saved = _flat_scheduler(128)
    row = {'confidence_median': .5, 'confidence_lower_quantile': .25,
           'low_confidence_fraction': .1, 'memory_gib': {str(n): 999999/n for n in SIX_WAY_LENGTHS}}
    config = {'model_name': 'linear', 'lambda_m_per_second': 0,
              'runtime_s': {str(n): float(n) for n in SIX_WAY_LENGTHS}}
    assert choose_runtime_length(saved, row, config) == 128
    config['lambda_m_per_second'] = 1
    assert choose_runtime_length(saved, row, config) == 32
    row['memory_gib'] = {str(n): n for n in SIX_WAY_LENGTHS}
    assert choose_runtime_length(saved, row, config) == 32
    config['runtime_s']['32'] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        choose_runtime_length(saved, row, config)


def test_confidence_bins_can_select_every_length(tmp_path):
    path, _ = config_file(tmp_path, 'confidence_sixway_direct')
    chosen = [decide('confidence_sixway_direct', sequence_id='unit', state_id='done',
                     availability='previous_accepted', result=_constant_chunk(value),
                     config_path=path, policy_version='0.3').action for value in (5,15,25,35,45,55)]
    assert chosen == list(SIX_WAY_LENGTHS[::-1])


def test_history_excludes_the_chunk_already_used_as_current_features(tmp_path, monkeypatch):
    path, _ = config_file(tmp_path, 'learned_direct')
    original, histories = runner.decide, []
    def observed(*args, **kwargs):
        histories.append(copy.deepcopy(kwargs['previous_chunks']))
        return original(*args, **kwargs)
    monkeypatch.setattr(runner, 'decide', observed)
    manifest = _manifest(350)
    runner.run_policy_session(AnalyticSession(350), manifest, np.asarray(manifest.frame_ids),
                              'learned_direct', config_path=path)
    assert histories[0] == []
    assert [c['chosen_length'] for c in histories[1]] == [48]
    assert [c['chosen_length'] for c in histories[2]] == [48,96]


def test_checkpoint_mutation_is_rejected(tmp_path):
    _, config = config_file(tmp_path, 'learned_direct')
    Path(config['scheduler_path']).write_text('{}')
    with pytest.raises(ValueError, match='checkpoint changed'):
        validate_sixway_config('learned_direct', config)


def calibration_payload():
    rows = []
    for split in ('train', 'val'):
        for i in range(2):
            rows.append({'split': split, 'availability': 'previous_accepted',
                'scene_family_id': split, 'sequence_id': split, 'boundary_index': i,
                'candidate_lengths': list(SIX_WAY_LENGTHS), 'confidence_median': float(i*10),
                'pass_ledger': {f'branch_{n}': [{'length': n,
                    'costs': {'runtime_s': n*(1 if split == 'train' else 1000), 'measured': False}}]
                    for n in SIX_WAY_LENGTHS}})
    return {'measured': False, 'rows': rows, 'failures': []}


def test_runtime_calibration_uses_train_candidate_passes_only():
    payload = calibration_payload()
    calibrated = training_calibration(payload)
    assert calibrated['runtime_s'] == {str(n): n for n in SIX_WAY_LENGTHS}
    assert calibrated['training_boundaries'] == 2
    payload['rows'][-1]['split'] = 'test'
    with pytest.raises(ValueError, match='no test'):
        training_calibration(payload)


def test_prepare_freezes_all_models_lambdas_and_checkpoint(tmp_path):
    rows = tmp_path / 'rows.json'
    rows.write_text(json.dumps(calibration_payload()))
    saved = _flat_scheduler(96)
    saved.update(availability='previous_accepted', measured=False, training_rows_sha256=file_sha256(rows))
    saved['models'] = {name: saved['models']['linear'] for name in ('linear','mlp','history_mlp','history_tree')}
    checkpoint = tmp_path / 'input.json'
    checkpoint.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='measured'):
        prepare_candidates(rows, checkpoint, tmp_path / 'real')
    out = tmp_path / 'candidates'
    candidates = prepare_candidates(rows, checkpoint, out, synthetic=True)
    assert len(candidates['configs']) == 26  # 6 fixed + random + 3 confidence + 4x4 learned
    assert candidates['synthetic']
    assert file_sha256(out / 'scheduler.json') == file_sha256(checkpoint)
    config = json.loads((out / 'linear_lambda_3.json').read_text())
    assert config['lambda_m_per_second'] == .1 and 'lambda_m_per_gib' not in config
    assert config['validation_candidate'] and not config['threshold_tuned']
    with pytest.raises(FileExistsError):
        prepare_candidates(rows, checkpoint, out, synthetic=True)


def test_freeze_requires_audit_and_selects_using_rollout_runtime(tmp_path, monkeypatch):
    # Isolate the already-tested raw auditor; selection still uses full canonical
    # records with three repetitions and deliberately conflicting error/runtime.
    from test_cost_objective import make_payload
    payload = make_payload({'fast': ([8,16],[.4,.4]), 'slow': ([12,24],[.1,.1])})
    configs = []
    for item in payload['configs']:
        identity = item['config_id']
        item['policy_name'] = 'fixed_48' if identity == 'fixed_48' else 'learned_direct'
        effective = {'manifest_version': '0.3', 'policy_name': item['policy_name'],
                     'policy_config': {'validation_candidate': True, 'model_name': identity}}
        configs.append({'config_id': identity, 'effective_config': effective})
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'configs': configs}))
    calls = []
    def audited(*args):
        calls.append(args)
        return payload, {'status': 'test_double_for_raw_auditor'}
    monkeypatch.setattr('adaptive_point4d.validation_artifacts.audit_validation_artifacts', audited)
    deployment = freeze_validation_selection(plan, tmp_path / 'index.json', tmp_path / 'out')
    assert calls
    assert deployment['selected']['config_id'] == 'fast'
    assert deployment['learned']['config_id'] == 'fast'
    assert deployment['budgets'][1]['chosen_config_id'] == 'slow'
    frozen = json.loads((tmp_path / 'out/learned_direct.json').read_text())
    assert frozen['validation_candidate'] is False
    assert frozen['selection_receipt_sha256'] == file_sha256(tmp_path / 'out/validation-selection.json')
    payload['records'][0]['split'] = 'test'
    with pytest.raises(ValueError, match='validation split'):
        freeze_validation_selection(plan, tmp_path / 'index.json', tmp_path / 'rejected')
    assert not (tmp_path / 'rejected').exists()


def test_sixway_batch_producer_audit_and_freeze(tmp_path, monkeypatch):
    """All nine policies, real CLI/artifacts/scorer; CUDA and Git mocked only."""
    from test_policy_batch import study_fixture
    from test_validation_artifacts import produce, source_stamp
    from adaptive_point4d.policy_batch import prepare_policy_batch
    from adaptive_point4d.validation_artifacts import audit_validation_artifacts
    from adaptive_point4d.policies import load_policy_config
    root = Path(__file__).resolve().parents[1]
    study = study_fixture(tmp_path, lengths=SIX_WAY_LENGTHS, frame_count=200)
    checkpoint = tmp_path / 'checkpoint.json'
    saved = _flat_scheduler(96)
    saved['measured'] = True  # Test-only mock of the measured training boundary.
    checkpoint.write_text(json.dumps(saved))
    configs = []
    policies = [*(f'fixed_{n}' for n in SIX_WAY_LENGTHS),
                'random_sixway_direct', 'confidence_sixway_direct', 'learned_direct']
    for policy in policies:
        config = load_policy_config()
        if policy == 'confidence_sixway_direct':
            config.update(validation_candidate=True, confidence_thresholds=[10,20,30,40,50])
        if policy == 'learned_direct':
            config.update(validation_candidate=True, scheduler_path=str(checkpoint),
                          scheduler_sha256=file_sha256(checkpoint), model_name='linear',
                          lambda_m_per_second=.001, runtime_s={str(n): float(n) for n in SIX_WAY_LENGTHS})
        path = tmp_path / f'{policy}.json'
        path.write_text(json.dumps(config))
        configs.append({'config_id': policy, 'policy_name': policy, 'policy_config_path': path.name})
    candidates = tmp_path / 'candidates.json'
    candidates.write_text(json.dumps({'schema_version': 1, 'kind': 'policy_batch_candidates_v1',
                                     'manifest_version': '0.3', 'configs': configs}))
    protocol = root / 'configs/policy_measurement_protocol.json'
    prepared = tmp_path / 'prepared'
    receipt = prepare_policy_batch(study, protocol, candidates, prepared, tmp_path / 'runs')
    assert receipt['measurement_jobs'] == 27
    commands = json.loads((prepared / 'commands.json').read_text())
    assert all(job['sequence_id'] == 'val-sequence' for job in commands['jobs'])
    assert commands['gates'][0]['kind'] == 'six_way_fixed128_smoke'
    assert 'freeze_scheduler_validation.py' in commands['selection_argv'][1]
    source = source_stamp()
    for job in commands['jobs']:
        name = job['config_id']
        produce(Path(job['run_dir']), tmp_path / 'val/bridged/runner_manifest.json',
                tmp_path / 'val/imported/sequence_manifest.json', protocol,
                name, job['repeat_id'], name, source, config_path=prepared / 'configs' / f'{name}.json')
    # Production still requires clean committed source. Unit fixtures only mock
    # that boundary; all raw arrays, hashes, warmups and scores are audited.
    monkeypatch.setattr('adaptive_point4d.validation_artifacts.verify_source_snapshot', lambda *a: None)
    plan, index = prepared / 'validation-plan.json', prepared / 'runs-index.json'
    canonical, audit = audit_validation_artifacts(plan, index)
    assert len(canonical['records']) == 27 and audit['actual_scores_recomputed']
    deployment = freeze_validation_selection(plan, index, tmp_path / 'frozen')
    assert deployment['test_data_used'] is False
    assert len(deployment['budgets']) == 3
    frozen_confidence = json.loads((tmp_path / 'frozen/confidence.json').read_text())
    validate_test_deployment('confidence_sixway_direct', frozen_confidence)
    frozen_confidence['confidence_thresholds'][0] += 1
    with pytest.raises(ValueError, match='parameters changed'):
        validate_test_deployment('confidence_sixway_direct', frozen_confidence)
    checkpoint.write_text('{}')
    with pytest.raises(ValueError, match='checkpoint changed'):
        audit_validation_artifacts(plan, index)
