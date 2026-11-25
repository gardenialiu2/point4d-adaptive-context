"""Audited reuse and paired runtime selection for the explicit single-pass amendment.

No fitting, automatic repeats, test-based selection, or GPU execution lives here.
Historical warmups remain in immutable archives. A candidate is timed against a
fixed48 run from the SAME video, device, input, core sources and warmup regime.
Different videos/settings may have different matched devices. Both actual video
runtimes are summed, with their own paired references, before budget selection.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import numpy as np

from adaptive_point4d.collection_backup import digest, restore_bundle
from adaptive_point4d.contracts import ChunkResult, GroundTruth
from adaptive_point4d.cost_objective import RUNTIME_SCOPE, _pilot, timing_definition_hash
from adaptive_point4d.measurement_provenance import canonical_sha256, file_sha256
from adaptive_point4d.metrics import score_chunk_result
from adaptive_point4d.validation_artifacts import _audit_journal, _audit_warmups, _hardware

ROOT = Path(__file__).resolve().parents[2]
CORE_FILES = tuple('src/adaptive_point4d/' + name + '.py' for name in
                   ('backbone', 'contracts', 'handoff', 'metrics', 'policies', 'runner', 'scheduler'))
ADMIN_CHANGES = {'scripts/run_policy.py', 'src/adaptive_point4d/measurement_provenance.py'}


def policy_signature(effective):
    value = copy.deepcopy(effective)
    value.pop('measurement_protocol', None)
    return canonical_sha256(value)


def _check_source(source, cache):
    key = canonical_sha256(source)
    if key in cache:
        return cache[key]
    if source.get('clean') is not True:
        raise ValueError('Dirty historical execution cannot be reused')
    for relative, sha in source['files'].items():
        raw = subprocess.check_output(['git', '-C', str(ROOT), 'show', source['source_revision'] + ':' + relative])
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('Historical source differs from its recorded Git tree')
        if relative not in ADMIN_CHANGES and file_sha256(ROOT / relative) != sha:
            raise ValueError('Execution/scoring code changed: ' + relative)
    if source['timing_definition_sha256'] != timing_definition_hash():
        raise ValueError('Actual full-policy timing definition changed')
    core = canonical_sha256({p: source['files'][p] for p in CORE_FILES})
    cache[key] = core
    return core


def audit_backups(backups, plan, *, split='val', allowed_config_ids=None):
    """Read only validation bundles; verify hashes, raw predictions/actions and scores.

    Every completed attempt is retained in the inventory, including extra old
    repeats. Failed attempts remain separate and cannot supply a successful row.
    No source pixels are reconstructed here; saved frozen pixel/query identities
    are checked against the input contracts. New GPU inputs require their normal
    byte-level preflight independently.
    """
    if split not in ('val', 'test'):
        raise ValueError('Only explicit val or held-out test audit is supported')
    if split == 'test' and not allowed_config_ids:
        raise ValueError('Test audit requires predeclared frozen policy IDs')
    configs = {c['config_id']: c for c in plan['configs']}
    rows, failures, cache = [], [], {}
    for archive in sorted(Path(backups).glob('*/*.tar.gz')):
        receipt = archive.with_name(archive.name[:-7] + '.verified.json')
        if not receipt.is_file():
            raise ValueError('Missing verified off-host receipt: ' + str(archive))
        ack = json.loads(receipt.read_text())
        if archive.stat().st_size != ack['bytes']:
            raise ValueError('Off-host archive byte count changed')
        with tarfile.open(archive) as tar:
            bundle = json.load(tar.extractfile('bundle.json'))
            if 'boundary/run.json' not in bundle['files']:
                continue  # Administrative summary, not an inference measurement.
            run = json.load(tar.extractfile('boundary/run.json'))
        if 'policy' not in run:
            continue  # Correctness/setup gates may also have a run.json.
        if run.get('split') != split:
            raise ValueError('Single-pass audit refuses mixed or undeclared split inference bundles')
        job = bundle['job']
        if job['config_id'] not in configs:
            raise ValueError('Unregistered historical configuration')
        if allowed_config_ids is not None and job['config_id'] not in allowed_config_ids:
            raise ValueError('Unfrozen policy rejected before reading its score')
        with tempfile.TemporaryDirectory(prefix='point4d-single-audit-') as temporary:
            restored = Path(temporary) / 'bundle'
            manifest = restore_bundle(archive, ack['verified_sha256'], restored)
            folder = restored / 'boundary'
            source = run['source_provenance']
            core = _check_source(source, cache)
            expected = configs[job['config_id']]['effective_config']
            if (run.get('runner_dirty') is not False or run.get('measurement_eligible') is not True
                    or run.get('dry_run') is not False or run.get('measurement_phase') != 'measurement'
                    or run.get('runtime_scope') != RUNTIME_SCOPE or run.get('seed') != 0
                    or policy_signature(run['effective_config']) != policy_signature(expected)
                    or run.get('runner_commit') != source['source_revision']):
                raise ValueError('Historical run is not a matching measured full-video execution')
            for name in ('input_manifest', 'sequence_manifest', 'ground_truth'):
                if file_sha256(restored / 'inputs' / (name + '.json')) != job['input_hashes'][name]:
                    raise ValueError('Frozen input contract differs from archived job')
            sequence = json.loads((restored / 'inputs/sequence_manifest.json').read_text())
            family = sequence['scene_family_id']
            if _pilot(run['sequence_id'], family):
                raise ValueError('Pilot families cannot be used for validation selection')
            if sequence['split'] != split or sequence['sequence_id'] != run['sequence_id']:
                raise ValueError('Archived sequence split or identity differs')
            hardware = _hardware(run['hardware'])
            provenance = {'archive': str(archive.resolve()), 'archive_sha256': ack['verified_sha256'],
                          'run_sha256': manifest['files']['boundary/run.json']['sha256'],
                          'original_run_dir': job['run_dir'], 'source_revision': source['source_revision']}
            if run['status'] != 'completed':
                failures.append({'config_id': job['config_id'], 'sequence_id': job['sequence_id'],
                                 'split': split, 'attempt_verified': True,
                                 'scene_family_id': family, 'input_hashes': job['input_hashes'],
                                 'error': run.get('error'), 'provenance': provenance})
                continue
            if run.get('fresh_tracker_session') is not True or run.get('rng_reset_before_execution') is not True:
                raise ValueError('Completed measurement requires a fresh session and reset RNG')
            if run.get('execution_backend') != {'kind': 'point4d_cuda', 'measured_backend': True,
                    'class': 'adaptive_point4d.handoff.Point4DBackend'}:
                raise ValueError('Synthetic or unknown backend cannot supply real measured results')
            result = ChunkResult.from_dict(json.loads((folder / 'chunk_result.json').read_text()))
            truth = GroundTruth.from_dict(json.loads((restored / 'inputs/ground_truth.json').read_text()))
            score = score_chunk_result(result, truth).to_dict()
            if score != json.loads((folder / 'score.json').read_text())['score']:
                raise ValueError('Historical score differs on recomputation')
            if score['n_valid'] <= 0 or score['n_missing_pred'] != 0 or not np.isfinite(score['epe']):
                raise ValueError('Incomplete or nonfinite predictions cannot supply a successful row')
            with np.load(folder / 'tracks.npz', allow_pickle=False) as raw:
                uv, ids, frames = raw['query_uv'], raw['query_ids'], raw['frame_ids']
                if (frames.tolist() != truth.frame_ids or ids.tolist() != truth.query_ids
                        or result.sequence_id != run['sequence_id']):
                    raise ValueError('Actual full-video frame/query cohort differs')
            _audit_journal(folder, run['passes'], run['decisions'], run['costs'], uv, ids, frames,
                           identity=run, result=result)
            _audit_warmups(folder, run, run['measurement_protocol'], uv, ids, frames)
            rows.append({'config_id': job['config_id'], 'sequence_id': job['sequence_id'],
                         'scene_family_id': family, 'split': split, 'measured': True,
                         'policy_signature': policy_signature(expected), 'hardware': hardware,
                         'core_source_sha256': core, 'checkpoint_sha256': run['hardware']['checkpoint_sha256'],
                         'scoring_protocol_sha256': source['scoring_protocol_sha256'],
                         'input_signature': run['input_signature'], 'input_hashes': job['input_hashes'],
                         'warmup_runs': run['warmup_runs'], 'seed': run['seed'], 'repeat_id': run['repeat_id'],
                         'started_utc': run['started_utc'], 'runtime_s': run['costs']['runtime_s'],
                         'runtime_scope': RUNTIME_SCOPE, 'epe_m': score['epe'],
                         'n_scored_valid_observations': score['n_valid'],
                         'peak_memory_gib': run['costs']['peak_cuda_allocated_bytes'] / 2**30,
                         'provenance': provenance, 'raw_journal_audited': True, 'score_recomputed': True})
    return {'records': rows, 'failed_attempts': failures, 'test_scores_read': split == 'test'}


def matched(candidate, reference):
    fields = ('sequence_id', 'scene_family_id', 'hardware', 'core_source_sha256',
              'checkpoint_sha256', 'scoring_protocol_sha256', 'input_signature', 'input_hashes',
              'warmup_runs', 'seed', 'runtime_scope', 'n_scored_valid_observations')
    return reference['config_id'] == 'fixed_48' and all(candidate[k] == reference[k] for k in fields)


def choose_saved(records, config_ids, sequences):
    """Choose earliest STARTED successful attempt, never a hindsight error/time winner."""
    selected, missing = [], []
    for config in config_ids:
        for sequence in sequences:
            candidates = sorted((r for r in records if r['config_id'] == config and r['sequence_id'] == sequence),
                                key=lambda r: (r['started_utc'], r['provenance']['run_sha256']))
            pair = None
            for row in candidates:
                references = sorted((r for r in records if matched(row, r)),
                                    key=lambda r: (r['started_utc'], r['provenance']['run_sha256']))
                if references:
                    pair = {'candidate': row, 'reference': references[0]}
                    break
            if pair is None:
                missing.append({'config_id': config, 'sequence_id': sequence})
            else:
                selected.append(pair)
    return selected, missing


def select_single_pass(pairs, config_ids, sequences, *, failed_attempts=()):
    """Freeze only a complete validation grid with paired per-video actual runtimes."""
    if len(set(config_ids)) != 20 or len(set(sequences)) != 2 or 'fixed_48' in config_ids:
        raise ValueError('Expected the frozen20 learned settings and two validation videos')
    expected = {(c, s) for c in config_ids for s in sequences}
    failed = {}
    for attempt in failed_attempts:
        key = attempt['config_id'], attempt['sequence_id']
        if key not in expected or attempt.get('split') != 'val' or attempt.get('attempt_verified') is not True:
            raise ValueError('Failure must come from a verified declared validation attempt')
        failed.setdefault(key, []).append(attempt)
    found, hardware_class, core, cohorts, policies = {}, None, None, {}, {}
    for pair in pairs:
        row, ref = pair['candidate'], pair['reference']
        key = row['config_id'], row['sequence_id']
        if key not in expected or key in found:
            raise ValueError('Duplicate or undeclared config/video pair')
        for record in (row, ref):
            if (record.get('split') != 'val' or record.get('measured') is not True
                    or record.get('raw_journal_audited') is not True or record.get('score_recomputed') is not True
                    or _pilot(record['sequence_id'], record['scene_family_id'])):
                raise ValueError('Only audited real non-pilot validation measurements can select')
            if (not np.isfinite(record['runtime_s']) or record['runtime_s'] <= 0
                    or not np.isfinite(record['epe_m']) or record['epe_m'] < 0):
                raise ValueError('Invalid measured runtime/error')
            cohort = {k: record[k] for k in ('scene_family_id', 'input_signature', 'input_hashes',
                                             'scoring_protocol_sha256', 'n_scored_valid_observations')}
            prior = cohorts.setdefault(record['sequence_id'], cohort)
            if prior != cohort:
                raise ValueError('Validation videos must share identical frames/queries/GT/scoring across settings')
            prior_policy = policies.setdefault(record['config_id'], record['policy_signature'])
            if prior_policy != record['policy_signature']:
                raise ValueError('Frozen setting changed between videos')
        if not matched(row, ref):
            raise ValueError('Candidate and fixed48 must match device/video/input/source/warmup regime')
        klass = {k: v for k, v in row['hardware'].items() if k != 'gpu_uuid'}
        if hardware_class is None:
            hardware_class, core = klass, row['core_source_sha256']
        if klass != hardware_class or row['core_source_sha256'] != core:
            raise ValueError('GPU class/software or core execution source changed across settings')
        found[key] = pair
    if set(found) | set(failed) != expected:
        raise ValueError('Incomplete single-pass validation grid; no selection or test allowed')
    table = []
    for config in config_ids:
        unavailable = [failed[(config, sequence)] for sequence in sequences if (config, sequence) not in found]
        if unavailable:
            table.append({'config_id': config, 'feasible': False, 'failures': unavailable,
                          'mean_video_epe_m': None, 'runtime_ratio_to_matched_fixed48': None})
            continue
        group = [found[(config, sequence)] for sequence in sequences]
        runtime = sum(p['candidate']['runtime_s'] for p in group)
        reference = sum(p['reference']['runtime_s'] for p in group)
        table.append({'config_id': config, 'feasible': True,
                      'mean_video_epe_m': float(np.mean([p['candidate']['epe_m'] for p in group])),
                      'total_runtime_s': runtime, 'matched_fixed48_total_runtime_s': reference,
                      'runtime_ratio_to_matched_fixed48': runtime / reference,
                      'peak_memory_gib': max(p['candidate']['peak_memory_gib'] for p in group),
                      'pairs': group})
    choices = []
    for name, budget in [('primary', 1.), ('secondary_1_25', 1.25), ('secondary_1_50', 1.5)]:
        eligible = [r for r in table if r['feasible'] and r['runtime_ratio_to_matched_fixed48'] <= budget]
        winner = min(eligible, key=lambda r: (r['mean_video_epe_m'], r['runtime_ratio_to_matched_fixed48'], r['config_id'])) if eligible else None
        choices.append({'budget_id': name, 'runtime_ratio': budget,
                        'chosen_config_id': winner['config_id'] if winner else None})
    return {'kind': 'single_pass_validation_freeze_v1', 'validation_only': True,
            'test_data_used': False, 'memory_role': 'reporting_only', 'training_performed': False,
            'measurement_rule': 'one completed run per setting/video; earliest started saved eligible run',
            'timing_rule': 'sum actual candidate video runtimes versus sum their matched fixed48 runtimes',
            'uncertainty': 'single observations; no repeated-run timing precision or significance claim',
            'selections': choices, 'validation_table': table}
