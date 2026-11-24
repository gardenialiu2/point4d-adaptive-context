"""Prepare frozen six-way candidates; deploy only from audited video rollouts."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import statistics

import numpy as np

from adaptive_point4d.contracts import SIX_WAY_LENGTHS
from adaptive_point4d.measurement_provenance import canonical_sha256, file_sha256
from adaptive_point4d.scheduler import load_scheduler, runtime_vector

MODELS = ('linear', 'mlp', 'history_mlp', 'history_tree')
LAMBDA_GRID = (0.0, 0.001, 0.01, 0.1)


def write_new(path, payload):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def training_calibration(payload):
    """Median *candidate-pass* seconds from train only, not continuation costs.

    This is a frozen proxy for the next decision, not a promised video runtime.
    Selection still uses complete measured validation rollout wall time.
    """
    if payload.get('failures'):
        raise ValueError('Resolve failed collection boundaries before preparing candidates')
    rows = payload.get('rows', [])
    if any(r.get('split') not in ('train', 'val') for r in rows):
        raise ValueError('Only train/val label rows are allowed; no test rows')
    families = {split: {r['scene_family_id'] for r in rows if r['split'] == split} for split in ('train', 'val')}
    if not all(families.values()) or families['train'] & families['val']:
        raise ValueError('Nonempty disjoint train/val families required')
    train = [r for r in rows if r['split'] == 'train' and r['availability'] == 'previous_accepted']
    if not train:
        raise ValueError('No causal training rows for calibration')
    seen, seconds, confidence = set(), {str(n): [] for n in SIX_WAY_LENGTHS}, []
    for row in train:
        key = (row['sequence_id'], row['boundary_index'])
        if key in seen:
            raise ValueError('Duplicate training boundary')
        seen.add(key)
        if row['candidate_lengths'] != list(SIX_WAY_LENGTHS):
            raise ValueError('Calibration requires all six lengths')
        confidence.append(float(row['confidence_median']))
        for n in SIX_WAY_LENGTHS:
            entry = row['pass_ledger'][f'branch_{n}'][0]
            costs = entry['costs']
            if entry['length'] != n:
                raise ValueError('Runtime calibration cannot use a shortened terminal candidate')
            if payload.get('measured') is True and costs.get('measured') is not True:
                raise ValueError('Measured calibration requires measured candidate passes')
            value = float(costs['runtime_s'])
            if not np.isfinite(value) or value <= 0:
                raise ValueError('Candidate runtime must be positive finite seconds')
            seconds[str(n)].append(value)
    if not np.isfinite(confidence).all():
        raise ValueError('Training confidence must be finite')
    runtime = {key: statistics.median(values) for key, values in seconds.items()}
    runtime_vector(runtime)
    return {'runtime_s': runtime, 'source_split': 'train', 'training_boundaries': len(train),
            'estimator': 'median_candidate_pass_runtime_s', 'memory_used_in_score': False,
            'confidence_grids': [np.quantile(confidence, quantiles).tolist() for quantiles in
                ([.1,.2,.3,.4,.5], [1/6,2/6,3/6,4/6,5/6], [.5,.6,.7,.8,.9])]}


def prepare_candidates(rows_path, scheduler_path, output, *, lambdas=LAMBDA_GRID, synthetic=False):
    """Freeze candidate enumeration before validation; never select a winner."""
    rows_path, scheduler_path, output = map(Path, (rows_path, scheduler_path, output))
    if output.exists():
        raise FileExistsError(output)
    payload = json.loads(rows_path.read_text())
    saved = load_scheduler(scheduler_path)
    if not synthetic and (payload.get('measured') is not True or saved.get('measured') is not True):
        raise ValueError('Research candidate preparation requires measured labels and scheduler')
    if (saved.get('availability') != 'previous_accepted' or saved.get('lengths') != list(SIX_WAY_LENGTHS)
            or saved.get('evidence_gate') != 'passed' or float(saved.get('lambda_m_per_gib', 0)) != 0):
        raise ValueError('Need a passed causal six-length error predictor trained with lambda zero')
    rows_hash = file_sha256(rows_path)
    if saved.get('training_rows_sha256') != rows_hash:
        raise ValueError('Scheduler training rows hash differs from supplied label file')
    if set(saved['models']) != set(MODELS):
        raise ValueError('All four models must be trained before enumeration')
    if not lambdas or len(set(lambdas)) != len(lambdas) or any(not np.isfinite(x) or x < 0 for x in lambdas):
        raise ValueError('Declare unique finite nonnegative runtime lambdas')
    calibration = training_calibration(payload)
    calibration['rows_sha256'] = rows_hash
    configs, files = [], {}
    for length in SIX_WAY_LENGTHS:
        configs.append({'config_id': f'fixed_{length}', 'policy_name': f'fixed_{length}'})
    configs.append({'config_id': 'random_sixway', 'policy_name': 'random_sixway_direct'})
    common = {'validation_candidate': True, 'threshold_tuned': False,
              'low_confidence_threshold': .5, 'lower_quantile': .25,
              'synthetic': synthetic, 'calibration_sha256': canonical_sha256(calibration)}
    for index, thresholds in enumerate(calibration['confidence_grids']):
        name = f'confidence_{index}'
        files[name] = {**common, 'confidence_thresholds': thresholds}
        configs.append({'config_id': name, 'policy_name': 'confidence_sixway_direct',
                        'policy_config_path': f'{name}.json'})
    for model in MODELS:
        for index, penalty in enumerate(lambdas):
            name = f'{model}_lambda_{index}'
            files[name] = {**common, 'model_name': model, 'lambda_m_per_second': float(penalty),
                'runtime_s': calibration['runtime_s'], 'runtime_estimator': calibration['estimator'],
                'scheduler_path': str((output / 'scheduler.json').resolve()),
                'scheduler_sha256': file_sha256(scheduler_path)}
            configs.append({'config_id': name, 'policy_name': 'learned_direct',
                            'policy_config_path': f'{name}.json'})
    output.mkdir(parents=True)
    # Byte-identical copy keeps checkpoint identity stable throughout the sweep.
    with (output / 'scheduler.json').open('xb') as stream:
        stream.write(scheduler_path.read_bytes())
    for name, config in files.items():
        write_new(output / f'{name}.json', config)
    write_new(output / 'calibration.json', calibration)
    candidates = {'schema_version': 1, 'kind': 'policy_batch_candidates_v1', 'manifest_version': '0.3',
                  'synthetic': synthetic, 'lambda_grid_m_per_second': list(lambdas), 'configs': configs}
    write_new(output / 'candidates.json', candidates)
    return candidates


def freeze_validation_selection(plan_path, runs_index_path, output):
    """Audit raw artifacts, select by rollout budgets, and write deployable config.

    Does not consume test outputs or launch any work. Fixed48 remains eligible.
    """
    from adaptive_point4d.validation_artifacts import audit_validation_artifacts
    from adaptive_point4d.cost_objective import select_validation_policy
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    canonical, audit = audit_validation_artifacts(plan_path, runs_index_path)
    receipt = select_validation_policy(canonical)
    receipt['raw_artifact_audit_sha256'] = canonical_sha256(audit)
    receipt['source_artifacts_read'] = True
    receipt['integration_limit'] = 'Actual test execution remains pending; selection uses audited validation videos only.'
    plan = json.loads(Path(plan_path).read_text())
    configs = {c['config_id']: c['effective_config'] for c in plan['configs']}
    if any(c['manifest_version'] != '0.3' for c in configs.values()):
        raise ValueError('Six-length deployment requires v0.3 validation runs')
    output.mkdir(parents=True)
    write_new(output / 'validation-selection.json', receipt)
    write_new(output / 'audit.json', audit)
    receipt_hash = file_sha256(output / 'validation-selection.json')

    def freeze(identity, filename):
        effective = configs[identity]
        config = copy.deepcopy(effective['policy_config'])
        config.update(validation_candidate=False, selection_receipt_sha256=receipt_hash,
                      selection_receipt_path=str((output / 'validation-selection.json').resolve()),
                      validation_config_sha256=canonical_sha256(effective),
                      validated_effective_config=copy.deepcopy(effective))
        if effective['policy_name'] == 'confidence_sixway_direct':
            config['threshold_tuned'] = True
        write_new(output / filename, config)
        return {'policy_name': effective['policy_name'], 'config_id': identity,
                'policy_config_path': str((output / filename).resolve())}

    primary = receipt['selections'][0]
    selected = freeze(primary['chosen_config_id'], 'selected-policy.json')
    # Keep the learned comparator explicit even if a fixed policy wins overall.
    eligible = [s for s in receipt['config_summaries'].values() if s['feasible']]
    learned = [s for s in eligible if s['policy_name'] == 'learned_direct'
               and s['total_median_runtime_s'] <= primary['runtime_limit_s']]
    confidence = [s for s in eligible if s['policy_name'] == 'confidence_sixway_direct']
    key = lambda s: (s['mean_video_epe_m'], s['total_median_runtime_s'], s['config_id'])
    learned_deployment = freeze(min(learned, key=key)['config_id'], 'learned_direct.json') if learned else None
    confidence_deployment = freeze(min(confidence, key=key)['config_id'], 'confidence.json') if confidence else None
    deployment = {'selected': selected, 'learned': learned_deployment, 'confidence': confidence_deployment,
                  'receipt_sha256': receipt_hash, 'test_data_used': False,
                  'learned_status': 'qualified_primary_budget' if learned else 'no_learned_candidate_met_primary_budget',
                  'confidence_selection': 'lowest_validation_error_among_successful_candidates',
                  'budgets': receipt['selections']}
    write_new(output / 'deployment.json', deployment)
    return deployment


def validate_test_deployment(policy_name, config):
    """Reject test-time retuning or an unattached selection receipt."""
    if policy_name not in ('learned_direct', 'confidence_sixway_direct'):
        return
    path = config.get('selection_receipt_path')
    if not path or file_sha256(path) != config.get('selection_receipt_sha256'):
        raise ValueError('Test policy requires its unchanged validation selection receipt')
    receipt = json.loads(Path(path).read_text())
    effective = config.get('validated_effective_config', {})
    identity = effective.get('config_id')
    summary = receipt.get('config_summaries', {}).get(identity, {})
    if (receipt.get('status') != 'validation_selection_completed' or receipt.get('test_data_used') is not False
            or summary.get('feasible') is not True or effective.get('policy_name') != policy_name
            or summary.get('config_sha256') != canonical_sha256(effective)
            or config.get('validation_config_sha256') != canonical_sha256(effective)):
        raise ValueError('Test policy differs from its audited validation configuration')
    expected = copy.deepcopy(effective['policy_config'])
    expected['validation_candidate'] = False
    if policy_name == 'confidence_sixway_direct':
        expected['threshold_tuned'] = True
    metadata = {'selection_receipt_path', 'selection_receipt_sha256',
                'validation_config_sha256', 'validated_effective_config'}
    if {k:v for k,v in config.items() if k not in metadata} != expected:
        raise ValueError('Test-time policy parameters changed after validation selection')
    if policy_name == 'learned_direct' and identity not in receipt['selections'][0]['eligible_config_ids']:
        raise ValueError('Learned test policy did not qualify for the primary runtime budget')
