"""Validation-only selection under predeclared runtime budgets; no trainer.

Canonical input JSON, version 1:
  kind: "canonical_validation_records_v1"
  reference_config_id: ID of a configs entry whose policy_name is "fixed_48"
  runner_source_sha256: shared execution-source hash
  repeat_seeds: three nonnegative integer seeds, matched across comparators
  execution_provenance: {source_revision (40-hex Git SHA), checkpoint_sha256,
    runner_source_sha256, callback_signature, timing_definition_sha256,
    warmup_protocol_sha256, scoring_protocol_sha256}; SHA256 fields are 64-hex.
  hardware: {gpu_name, gpu_uuid, gpu_total_memory_bytes, torch_version,
             cuda_version, precision} (identical on every record)
  configs: [{config_id, policy_name, config_sha256, decision_timing}]
  cohort: [{sequence_id, scene_family_id, input_signature, evaluation_signature}]
  records: one row per config x sequence x repeat_id in [0,1,2], containing
    config_id/config_sha256, all four cohort identity fields, hardware,
    split="val", repeat_id, seed, decision_timing, measurement_phase="measurement",
    status="completed"|"failed"|"oom", measured=true,
    runtime_scope="full_policy_execution_wall", runtime_s,
    epe_scope="video_mean_epe_m", epe_m, peak_allocated_bytes,
    peak_reserved_bytes, n_scored_valid_observations (positive integer),
    n_missing_predictions=0, n_nonfinite_predictions=0, and provenance {run_path, run_sha256, score_path,
    score_sha256, runner_source_sha256, execution_provenance}. Failed/OOM rows retain actual run
    provenance, failure_reason, and null unavailable metrics/score provenance.

Input signatures must cover exactly the RGB preprocessing, frames, query IDs,
query pixels/order and resolution. Evaluation signatures must cover annotations,
validity masks, coordinate/scale conventions and scoring protocol. This module
checks declared identities and provenance syntax; it never reads those source
artifacts. An audited raw-run/scorer adapter remains a separate prerequisite.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OBJECTIVE = ROOT / 'configs/cost_objective.json'
RUNTIME_SCOPE = 'full_policy_execution_wall'
RUNTIME_DEFINITION = ('All attempted passes and rejections, state copies, feature/decision computation, '
                      'and on_pass/on_event journaling; excludes input preparation, model loading, '
                      'warmup, and final validation/export serialization.')
REPEATS = (0, 1, 2)
PILOT_FAMILIES = ('pointodyssey-r4_new_f', 'pointodyssey-scene_d78_0318_3rd')


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _sha(value, name):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{name} must be a lowercase SHA256')
    return value


def _canonical_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def load_objective(path=DEFAULT_OBJECTIVE):
    objective = json.loads(Path(path).read_text())
    required = {
        'objective_version': '1.0', 'objective_id': 'validation_runtime_budget_epe_v1',
        'status': 'predeclared_unfitted', 'selection_split': 'val',
        'reference_policy_name': 'fixed_48', 'runtime_scope': RUNTIME_SCOPE,
        'runtime_scope_definition': RUNTIME_DEFINITION,
        'measurement_repeats': [0, 1, 2],
        'runtime_aggregation': 'median_per_video_then_sum_videos',
        'quality_metric': 'video_mean_epe_m',
        'quality_aggregation': 'mean_repeats_per_video_then_unweighted_mean_videos',
        'memory_role': 'feasibility_and_reporting_only',
        'input_format': 'canonical_validation_records_v1',
        'tie_break': ['lower_mean_video_epe_m', 'lower_total_median_runtime_s', 'lexicographic_config_id'],
        'budgets': [{'budget_id': 'primary', 'runtime_ratio': 1.0},
                    {'budget_id': 'secondary_1_25', 'runtime_ratio': 1.25},
                    {'budget_id': 'secondary_1_50', 'runtime_ratio': 1.5}],
        'forbidden_development_families': list(PILOT_FAMILIES),
    }
    for key, expected in required.items():
        if objective.get(key) != expected:
            raise ValueError(f'Objective {key} differs from the predeclared protocol')
    return objective


def _check_objective(value):
    # Validate an injected objective by the same rules without changing protocol.
    canonical = load_objective()
    for key in ('objective_version', 'objective_id', 'status', 'selection_split', 'reference_policy_name',
                'runtime_scope', 'runtime_scope_definition', 'measurement_repeats', 'runtime_aggregation', 'quality_metric',
                'quality_aggregation', 'memory_role', 'input_format', 'tie_break', 'budgets',
                'forbidden_development_families'):
        if value.get(key) != canonical[key]:
            raise ValueError(f'Objective {key} differs from the predeclared protocol')


def _pilot(sequence, family):
    normalize = lambda value: re.sub('[^a-z0-9]', '', value.lower())
    # Include official raw family spellings so merely omitting the dataset prefix
    # cannot turn the two already-inspected development scenes into validation.
    blocked = ['r4newf', 'scened7803183rd']
    return any(token in normalize(sequence) or token in normalize(family) for token in blocked)


def timing_definition_hash():
    """Public fingerprint an audited measurement adapter must declare."""
    return _canonical_hash({'runtime_scope': RUNTIME_SCOPE, 'definition': RUNTIME_DEFINITION})


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _metric_failure(row, capacity):
    if row['status'] in ('failed', 'oom'):
        _text(row.get('failure_reason'), 'failure_reason')
        return row['status'] + ': ' + row['failure_reason']
    if not _positive(row.get('runtime_s')):
        return 'completed runtime must be finite and positive'
    if (type(row.get('n_scored_valid_observations')) is not int or row['n_scored_valid_observations'] <= 0
            or type(row.get('n_missing_predictions')) is not int or row['n_missing_predictions'] != 0
            or type(row.get('n_nonfinite_predictions')) is not int or row['n_nonfinite_predictions'] != 0):
        return 'completed scores need positive valid observations and zero missing/nonfinite predictions'
    epe = row.get('epe_m')
    if type(epe) not in (int, float) or not math.isfinite(epe) or epe < 0:
        return 'completed EPE must be finite and nonnegative'
    allocated, reserved = row.get('peak_allocated_bytes'), row.get('peak_reserved_bytes')
    if (type(allocated) is not int or type(reserved) is not int
            or not 0 < allocated <= reserved <= capacity):
        return 'completed memory must be positive allocated <= reserved <= GPU capacity'
    return None


def select_validation_policy(payload: dict, *, objective: dict | None = None) -> dict:
    """Select one immutable config per declared budget, preserving every failure.

    Structural/cohort/provenance violations abort selection. An explicit failed,
    OOM, or invalid-metric candidate measurement makes that entire configuration
    infeasible. No subset of its successful repeats/videos is selected instead.
    The reference must be complete and successful and remains a valid fallback.
    """
    objective = load_objective() if objective is None else objective
    _check_objective(objective)
    if (type(payload.get('schema_version')) is not int or payload.get('schema_version') != 1
            or payload.get('kind') != 'canonical_validation_records_v1'):
        raise ValueError('Expected canonical_validation_records_v1 schema_version=1')
    runner_hash = _sha(payload.get('runner_source_sha256'), 'runner_source_sha256')
    repeat_seeds = payload.get('repeat_seeds')
    if (not isinstance(repeat_seeds, list) or len(repeat_seeds) != 3
            or any(type(seed) is not int or seed < 0 for seed in repeat_seeds)):
        raise ValueError('repeat_seeds must predeclare three nonnegative integer seeds')
    execution = payload.get('execution_provenance')
    if not isinstance(execution, dict):
        raise ValueError('Explicit shared execution provenance is required')
    if re.fullmatch('[0-9a-f]{40}', str(execution.get('source_revision'))) is None:
        raise ValueError('execution source_revision must be a full 40-hex Git SHA')
    for key in ('checkpoint_sha256', 'runner_source_sha256', 'callback_signature',
                'timing_definition_sha256', 'warmup_protocol_sha256', 'scoring_protocol_sha256'):
        _sha(execution.get(key), 'execution.' + key)
    if execution['runner_source_sha256'] != runner_hash:
        raise ValueError('Execution and declared runner source hashes differ')
    timing_hash = timing_definition_hash()
    if execution['timing_definition_sha256'] != timing_hash:
        raise ValueError('Execution timing definition differs from the declared wall-time scope')
    hardware = payload.get('hardware')
    if not isinstance(hardware, dict):
        raise ValueError('hardware must be an explicit shared hardware identity')
    for key in ('gpu_name', 'gpu_uuid', 'torch_version', 'cuda_version', 'precision'):
        _text(hardware.get(key), 'hardware.' + key)
    capacity = hardware.get('gpu_total_memory_bytes')
    if type(capacity) is not int or capacity <= 0:
        raise ValueError('hardware GPU capacity must be positive bytes')
    configs = {}
    for entry in payload.get('configs', []):
        identity = _text(entry.get('config_id'), 'config_id')
        if identity in configs:
            raise ValueError('Duplicate declared config_id')
        configs[identity] = {'config_id': identity, 'policy_name': _text(entry.get('policy_name'), 'policy_name'),
                             'config_sha256': _sha(entry.get('config_sha256'), 'config_sha256'),
                             'decision_timing': entry.get('decision_timing')}
        if entry.get('decision_timing') not in ('direct', 'inspect_and_retry'):
            raise ValueError('Configurations must declare direct or inspect_and_retry timing')
    reference_id = _text(payload.get('reference_config_id'), 'reference_config_id')
    if (reference_id not in configs or configs[reference_id]['policy_name'] != 'fixed_48'
            or configs[reference_id]['decision_timing'] != 'direct'):
        raise ValueError('Reference must declare the fixed_48 policy configuration')
    cohort = {}
    for item in payload.get('cohort', []):
        sequence = _text(item.get('sequence_id'), 'sequence_id')
        family = _text(item.get('scene_family_id'), 'scene_family_id')
        if sequence in cohort:
            raise ValueError('Duplicate declared cohort sequence')
        if _pilot(sequence, family):
            raise ValueError('Already-inspected development pilot families cannot be validation data')
        cohort[sequence] = {'sequence_id': sequence, 'scene_family_id': family,
                            'input_signature': _sha(item.get('input_signature'), 'input_signature'),
                            'evaluation_signature': _sha(item.get('evaluation_signature'), 'evaluation_signature')}
    if not cohort:
        raise ValueError('Validation cohort must not be empty')
    rows = {}
    provenance = []
    seen_run_hashes, seen_run_paths = set(), set()
    records = payload.get('records')
    if not isinstance(records, list) or not records:
        raise ValueError('Validation records must not be empty')
    for row in records:
        if row.get('split') != 'val':
            raise ValueError('Only validation split records are accepted; train/test/mixed data rejected')
        if row.get('measured') is not True:
            raise ValueError('Unmeasured records cannot select a frozen validation policy')
        if row.get('measurement_phase') != 'measurement':
            raise ValueError('Warmup runs cannot substitute for measured repetitions')
        if row.get('runtime_scope') != RUNTIME_SCOPE:
            raise ValueError('Runtime scope must be full_policy_execution_wall from the same policy runner')
        if row.get('epe_scope') != 'video_mean_epe_m':
            raise ValueError('EPE scope must be video_mean_epe_m')
        if row.get('hardware') != hardware:
            raise ValueError('Hardware identities must match across reference/candidates/repeats')
        config, sequence, repeat = row.get('config_id'), row.get('sequence_id'), row.get('repeat_id')
        if config not in configs or sequence not in cohort:
            raise ValueError('Record configuration/video falls outside the declared cohort')
        if row.get('config_sha256') != configs[config]['config_sha256']:
            raise ValueError('Immutable configuration hash changed across measurements')
        if row.get('decision_timing') != configs[config]['decision_timing']:
            raise ValueError('Record decision timing differs from its frozen configuration')
        if any(row.get(key) != value for key, value in cohort[sequence].items()):
            raise ValueError('Record family/input/evaluation signature differs from the reference cohort')
        if type(repeat) is not int or repeat not in REPEATS:
            raise ValueError('repeat_id must be one of 0,1,2')
        if type(row.get('seed')) is not int or row['seed'] != repeat_seeds[repeat]:
            raise ValueError('Measurement seeds must match the declared schedule across comparators')
        key = config, sequence, repeat
        if key in rows:
            raise ValueError('Duplicate configuration/video/repeat record')
        if row.get('status') not in ('completed', 'failed', 'oom'):
            raise ValueError('Record status must be completed, failed, or oom')
        source = row.get('provenance')
        if not isinstance(source, dict):
            raise ValueError('Every attempted run needs source provenance')
        _text(source.get('run_path'), 'provenance.run_path')
        _sha(source.get('run_sha256'), 'provenance.run_sha256')
        if source['run_sha256'] in seen_run_hashes or source['run_path'] in seen_run_paths:
            raise ValueError('A reused source run artifact cannot count as another measurement')
        seen_run_hashes.add(source['run_sha256'])
        seen_run_paths.add(source['run_path'])
        if source.get('runner_source_sha256') != runner_hash:
            raise ValueError('All records must come from the identical policy-runner source')
        if source.get('execution_provenance') != execution:
            raise ValueError('Source revision/checkpoint/callback/timing/warmup/scorer provenance differs')
        if row['status'] == 'completed':
            _text(source.get('score_path'), 'provenance.score_path')
            _sha(source.get('score_sha256'), 'provenance.score_sha256')
        elif (source.get('score_path') is not None or source.get('score_sha256') is not None):
            raise ValueError('Failed/OOM records must not claim a completed score artifact')
        rows[key] = row
        provenance.append({'config_id': config, 'sequence_id': sequence, 'repeat_id': repeat, **source})
    expected = {(config, sequence, repeat) for config in configs for sequence in cohort for repeat in REPEATS}
    if set(rows) != expected:
        missing = sorted(expected - set(rows))
        raise ValueError(f'Missing configuration/video/repeat measurements: {missing}')
    for sequence in cohort:
        expected_count = rows[reference_id, sequence, 0].get('n_scored_valid_observations')
        for config in configs:
            for repeat in REPEATS:
                row = rows[config, sequence, repeat]
                count = row.get('n_scored_valid_observations')
                if (row['status'] == 'completed' and type(expected_count) is int and expected_count > 0
                        and type(count) is int and count > 0 and count != expected_count):
                    raise ValueError('Scored valid-observation count differs from the reference cohort')
    summaries = {}
    for config in sorted(configs):
        failures, videos = [], {}
        observed_peaks = {'allocated': [], 'reserved': []}
        for sequence in sorted(cohort):
            group = [rows[config, sequence, repeat] for repeat in REPEATS]
            bad = []
            for row in group:
                reason = _metric_failure(row, capacity)
                if reason:
                    failure = {'sequence_id': sequence, 'repeat_id': row['repeat_id'], 'reason': reason}
                    failures.append(failure)
                    bad.append(failure)
                for kind in observed_peaks:
                    value = row.get('peak_' + kind + '_bytes')
                    if type(value) is int and value >= 0:
                        observed_peaks[kind].append(value)
            videos[sequence] = {'measurement_repeats': list(REPEATS), 'feasible': not bad,
                                'median_runtime_s': statistics.median([r['runtime_s'] for r in group]) if not bad else None,
                                'mean_epe_m': statistics.mean([r['epe_m'] for r in group]) if not bad else None}
        total_runtime = sum(v['median_runtime_s'] for v in videos.values()) if not failures else None
        quality = statistics.mean([v['mean_epe_m'] for v in videos.values()]) if not failures else None
        if not failures and (not math.isfinite(total_runtime) or not math.isfinite(quality)):
            failures.append({'reason': 'nonfinite aggregate runtime or quality'})
            total_runtime = quality = None
        if config == reference_id and failures:
            raise ValueError(f'Invalid fixed48 reference measurements: {failures}')
        summaries[config] = {**configs[config], 'feasible': not failures,
                             'infeasibility_reasons': failures, 'videos': videos,
                             'total_median_runtime_s': total_runtime,
                             'mean_video_epe_m': quality,
                             'max_observed_peak_allocated_bytes': max(observed_peaks['allocated'], default=None),
                             'max_observed_peak_reserved_bytes': max(observed_peaks['reserved'], default=None),
                             'memory_observation_complete': all(len(values) == len(cohort) * 3 for values in observed_peaks.values())}
    reference_runtime = summaries[reference_id]['total_median_runtime_s']
    selections = []
    for budget in objective['budgets']:
        limit = budget['runtime_ratio'] * reference_runtime
        if not math.isfinite(limit):
            raise ValueError('Nonfinite budget from invalid reference runtime magnitude')
        eligible = [item for item in summaries.values()
                    if item['feasible'] and item['total_median_runtime_s'] <= limit]
        winner = min(eligible, key=lambda item: (item['mean_video_epe_m'], item['total_median_runtime_s'], item['config_id']))
        selections.append({**budget, 'runtime_limit_s': limit,
                           'chosen_config_id': winner['config_id'], 'chosen_config_sha256': winner['config_sha256'],
                           'chosen_policy_name': winner['policy_name'], 'mean_video_epe_m': winner['mean_video_epe_m'],
                           'total_median_runtime_s': winner['total_median_runtime_s'],
                           'observed_runtime_ratio': winner['total_median_runtime_s'] / reference_runtime,
                           'eligible_config_ids': sorted(item['config_id'] for item in eligible),
                           'reference_fallback_selected': winner['config_id'] == reference_id})
    return {'selection_version': 1, 'status': 'validation_selection_completed',
            'objective_id': objective['objective_id'], 'objective_sha256': _canonical_hash(objective),
            'canonical_measurements_sha256': _canonical_hash(payload),
            'validation_only': True, 'test_data_used': False, 'training_performed': False,
            'penalty_fitted': False, 'peak_memory_penalty_used': False,
            'reference_config': configs[reference_id], 'reference_total_median_runtime_s': reference_runtime,
            'validation_cohort': [cohort[name] for name in sorted(cohort)],
            'validation_cohort_sha256': _canonical_hash([cohort[name] for name in sorted(cohort)]),
            'hardware': hardware, 'runner_source_sha256': runner_hash,
            'execution_provenance': execution,
            'repeat_seeds': repeat_seeds,
            'config_summaries': summaries, 'selections': selections,
            'source_provenance': provenance, 'source_artifacts_read': False,
            'integration_limit': 'Canonical declarations checked; raw run/scorer hashes and split provenance need a future audited adapter. No learned policy is supplied or trained.'}
