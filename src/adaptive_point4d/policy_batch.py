"""Prepare a bounded validation batch without executing commands or renting GPUs."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import re
import tempfile

from adaptive_point4d.contracts import SequenceManifest
from adaptive_point4d.input_bridge import validate_study_declaration
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.measurement_provenance import (
    build_effective_config, canonical_sha256, file_sha256, load_measurement_protocol,
)
from adaptive_point4d.paired_runner import validate_execution_inputs
from adaptive_point4d.policies import load_policy_config
from adaptive_point4d.runner import VERIFICATION_POLICIES, policy_contract

ROOT = Path(__file__).resolve().parents[2]


def _new_path(value):
    requested = Path(value)
    if requested.exists() or requested.is_symlink():
        raise FileExistsError(requested)
    return requested.resolve()


def _write(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _slug(value):
    if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) is None:
        raise ValueError('Batch config/sequence IDs must be safe directory names')
    return value


def freeze_study_from_bridges(bridge_directories, output):
    """Freeze actual artifact references after all split/family checks pass.

    Splits and scene families come from the imported contracts; this helper does
    not assign or change them. It fingerprints test GT bytes without scoring it.
    """
    output = _new_path(output)
    study = {'schema_version': 1, 'kind': 'point4d_study_split_manifest', 'sequences': []}
    for directory in bridge_directories:
        directory = Path(directory).resolve()
        receipt = json.loads((directory / 'input_bridge.json').read_text())
        paths = {'sequence_manifest': (directory / receipt['provenance']['sequence_manifest']).resolve(),
                 'ground_truth': (directory / receipt['provenance']['ground_truth']).resolve(),
                 'runner_manifest': directory / 'runner_manifest.json'}
        if receipt['runner_manifest_sha256'] != file_sha256(paths['runner_manifest']):
            raise ValueError('Runner manifest differs from its preparation receipt')
        manifest = SequenceManifest.from_dict(json.loads(paths['sequence_manifest'].read_text()))
        row = {key: getattr(manifest, key) for key in ('sequence_id', 'scene_family_id', 'split')}
        for key, path in paths.items():
            row[key] = {'path': os.path.relpath(path, output.parent), 'sha256': file_sha256(path)}
        study['sequences'].append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', prefix='.study-check-',
                                     dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(study, allow_nan=False))
    try:
        validate_study_declaration(temporary)
    finally:
        temporary.unlink()
    _write(output, study)
    return validate_study_declaration(output)['validation']


def prepare_policy_batch(study_path, protocol_path, candidates_path, output, runs_root, *,
                         python_command='.venv/bin/python', order_seed=0):
    """Write reviewed argv lists, prefix-gate inputs and adapter/index contracts.

    Candidate JSON is {schema_version:1, kind:'policy_batch_candidates_v1',
    configs:[{config_id,policy_name,policy_config_path?:relative-to-candidates,
    threshold?:number}]}. It declares executable candidates, not selected policies.
    No commands are executed and no environment/data/weights are installed.
    """
    output, runs_root = _new_path(output), _new_path(runs_root)
    if type(order_seed) is not int or order_seed < 0 or not isinstance(python_command, str) or not python_command:
        raise ValueError('A nonnegative order seed and Python command are required')
    if output == runs_root or output in runs_root.parents or runs_root in output.parents:
        raise ValueError('Run artifacts must use a separate directory from the frozen preparation')
    study_path, protocol_path, candidates_path = [Path(p).resolve() for p in (study_path, protocol_path, candidates_path)]
    study = validate_study_declaration(study_path)
    protocol = load_measurement_protocol(protocol_path)
    candidates = json.loads(candidates_path.read_text())
    if (candidates.get('schema_version') != 1 or candidates.get('kind') != 'policy_batch_candidates_v1'
            or not isinstance(candidates.get('configs'), list) or not candidates['configs']):
        raise ValueError('Expected nonempty policy_batch_candidates_v1 configs')
    if candidates.get('synthetic'):
        raise ValueError('Synthetic candidates cannot prepare a research batch')
    manifest_version = candidates.get('manifest_version', '0.2')
    six_way = manifest_version == '0.3'
    configurations, config_specs = [], {}
    for candidate in candidates['configs']:
        identity = _slug(candidate.get('config_id'))
        if identity in config_specs:
            raise ValueError('Duplicate batch configuration ID')
        policy = candidate.get('policy_name')
        if not isinstance(policy, str) or not policy:
            raise ValueError('Candidate policy_name must be a nonempty string')
        if policy in VERIFICATION_POLICIES:
            raise ValueError('Scripted verification policies cannot be research candidates')
        config_path = candidate.get('policy_config_path')
        config_path = (candidates_path.parent / config_path).resolve() if config_path else None
        config = load_policy_config(config_path)
        if config.get('synthetic'):
            raise ValueError('Synthetic policy configuration cannot prepare a research batch')
        threshold = candidate.get('threshold')
        if threshold is not None and (type(threshold) not in (int, float) or not math.isfinite(threshold)):
            raise ValueError('Threshold overrides must be finite numbers')
        if policy and policy.startswith('confidence_') and config.get('threshold_tuned') is not True and not (six_way and config.get('validation_candidate') is True):
            raise ValueError('Supply an explicit Part B policy configuration; placeholder confidence settings are not frozen')
        if (policy.startswith('confidence_') and threshold is not None
                and threshold != float(config['low_confidence_threshold'])):
            raise ValueError('Confidence threshold override differs from the frozen Part B configuration')
        effective = build_effective_config(identity, policy, config, protocol,
                                            manifest_version=manifest_version, threshold=threshold)
        configurations.append({'config_id': identity, 'effective_config': effective,
                               'config_sha256': canonical_sha256(effective)})
        config_specs[identity] = {'policy_name': policy, 'configuration': config,
                                  'threshold': candidate.get('threshold')}
    references = [c['config_id'] for c in configurations if c['effective_config']['policy_name'] == 'fixed_48']
    if len(references) != 1:
        raise ValueError('Declare exactly one fixed_48 reference configuration')
    required = {'fixed_32', 'fixed_48', 'fixed_64', 'random_threeway_direct'}
    if six_way:
        required = {*(f'fixed_{n}' for n in (32,48,64,80,96,128)), 'random_sixway_direct'}
    if not required.issubset({c['effective_config']['policy_name'] for c in configurations}):
        raise ValueError('Batch must include fixed32/48/64 and a seeded three-way direct random comparator')
    videos = []
    for row in study['sequences']:
        if row['split'] != 'val':
            continue
        _slug(row['sequence_id'])
        paths = {key: (study_path.parent / row[key]['path']).resolve()
                 for key in ('runner_manifest', 'sequence_manifest', 'ground_truth')}
        manifest = SequenceManifest.from_dict(row['loaded_sequence_manifest'])
        if manifest.manifest_version != manifest_version or manifest.sampling_stride != 1:
            raise ValueError('Study manifest must match the candidate version and use consecutive source frames')
        if len(manifest.frame_ids) < 120 or len(manifest.queries) > 32:
            raise ValueError('Current correctness gate requires at least120frames and at most32queries')
        images, uv, ids, frames, info = load_inputs(paths['runner_manifest'])
        validate_execution_inputs(images, uv, ids, frames, manifest)
        runner = json.loads(paths['runner_manifest'].read_text())
        bridge = runner['input_bridge']
        for key in ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256'):
            if info[key] != bridge[key]:
                raise ValueError('Actual prepared inputs changed after bridge preparation: ' + key)
        for candidate in configurations:
            policy_contract(candidate['effective_config']['policy_name'], manifest)
        prefix_runner = dict(runner)
        prefix_runner['input'] = info['source_path']
        prefix_runner['max_frames'] = 120
        # The original bridge fingerprints the full clip. Prefix files are only
        # gate inputs, not replacement study inputs or validation measurements.
        prefix_runner.pop('input_bridge', None)
        prefix_sequence = manifest.to_dict()
        prefix_sequence['frame_ids'] = manifest.frame_ids[:120]
        prefix_sequence['annotation_path'] = str(paths['ground_truth'])
        videos.append({'row': row, 'paths': paths, 'prefix_runner': prefix_runner,
                       'prefix_sequence': prefix_sequence,
                       'processed_input_hashes': {key: info[key] for key in (
                           'processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256')}})
        del images
    plan = {'schema_version': 1, 'kind': 'validation_artifact_plan_v1',
            'study_manifest': {'path': str(study_path), 'sha256': file_sha256(study_path)},
            'measurement_protocol': {'path': str(protocol_path), 'sha256': file_sha256(protocol_path)},
            'reference_config_id': references[0], 'configs': configurations}
    jobs, gates, index = [], [], []
    for video in videos:
        identity, paths = video['row']['sequence_id'], video['paths']
        gate_dir = runs_root / 'gates' / identity
        gates.append({'sequence_id': identity, 'output': str(gate_dir),
                      'argv': [python_command, str(ROOT / 'scripts/verify_policy_gpu.py'),
                               '--manifest', str(output / 'gate-inputs' / identity / 'input.json'),
                               '--sequence-manifest', str(output / 'gate-inputs' / identity / 'sequence.json'),
                               '--lengths', '32', '48', '64', '--output', str(gate_dir)]})
        if six_way:
            gates[-1] = {'sequence_id': identity, 'output': str(gate_dir),
                'kind': 'six_way_fixed128_smoke',
                'argv': [python_command, str(ROOT / 'scripts/run_policy.py'),
                         '--manifest', str(paths['runner_manifest']),
                         '--sequence-manifest', str(paths['sequence_manifest']),
                         '--policy', 'fixed_128', '--output', str(gate_dir)]}
        for config in configurations:
            spec, name = config_specs[config['config_id']], config['config_id']
            for repeat in range(3):
                destination = runs_root / 'measurements' / identity / name / f'repeat-{repeat}'
                argv = [python_command, str(ROOT / 'scripts/run_policy.py'),
                        '--manifest', str(paths['runner_manifest']),
                        '--sequence-manifest', str(paths['sequence_manifest']),
                        '--policy', spec['policy_name'], '--policy-config', str(output / 'configs' / (name + '.json')),
                        '--measurement-protocol', str(protocol_path), '--repeat-id', str(repeat),
                        '--config-id', name, '--seed', str(protocol['repeat_seeds'][repeat]),
                        '--output', str(destination)]
                if spec['threshold'] is not None:
                    argv += ['--threshold', str(spec['threshold'])]
                score = destination / 'score.json'
                job = {'config_id': name, 'sequence_id': identity, 'repeat_id': repeat,
                       'run_dir': str(destination), 'score_path': str(score), 'run_argv': argv,
                       'score_argv': [python_command, str(ROOT / 'scripts/evaluate.py'),
                                      '--result', str(destination / 'chunk_result.json'),
                                      '--ground-truth', str(paths['ground_truth']),
                                      '--manifest', str(paths['sequence_manifest']),
                                      '--require-costs', '--out', str(score)]}
                jobs.append(job)
                index.append({key: job[key] for key in ('config_id', 'sequence_id', 'repeat_id', 'run_dir', 'score_path')})
    random.Random(order_seed).shuffle(jobs)
    commands = {'schema_version': 1, 'kind': 'prepared_policy_batch_v1',
                'purpose': 'Validation collection only; test scenes must remain unscored',
                'paid_session_authorized': False, 'commands_executed': False,
                'execution_order_seed': order_seed, 'gates': gates, 'jobs': jobs,
                'run_root': str(runs_root), 'source_root': str(ROOT),
                'study_sha256': file_sha256(study_path), 'protocol_sha256': file_sha256(protocol_path),
                'actual_validation_input_hashes': {v['row']['sequence_id']: v['processed_input_hashes'] for v in videos},
                'adapter_argv': [python_command, str(ROOT / 'scripts/audit_validation_records.py'),
                                 '--plan', str(output / 'validation-plan.json'),
                                 '--runs-index', str(output / 'runs-index.json'),
                                 '--output', str(runs_root / 'canonical-validation.json')],
                'selection_argv': [python_command, str(ROOT / 'scripts/select_validation_policy.py'),
                                   '--records', str(runs_root / 'canonical-validation.json'),
                                   '--output', str(runs_root / 'validation-selection.json')],
                'confidence_or_learned_candidates_supplied': any(
                    c['effective_config']['policy_name'].startswith(('confidence_', 'learned_')) for c in configurations)}
    if six_way:
        commands['selection_argv'] = [python_command, str(ROOT / 'scripts/freeze_scheduler_validation.py'),
            '--plan', str(output / 'validation-plan.json'), '--runs-index', str(output / 'runs-index.json'),
            '--output', str(runs_root / 'frozen-selection')]
    output.mkdir(parents=True, exist_ok=False)
    (output / 'configs').mkdir()
    for name, spec in config_specs.items():
        _write(output / 'configs' / (name + '.json'), spec['configuration'])
    for video in videos:
        target = output / 'gate-inputs' / video['row']['sequence_id']
        target.mkdir(parents=True)
        _write(target / 'input.json', video['prefix_runner'])
        _write(target / 'sequence.json', video['prefix_sequence'])
    _write(output / 'validation-plan.json', plan)
    _write(output / 'runs-index.json', {'schema_version': 1, 'kind': 'policy_run_artifact_index_v1', 'runs': index})
    _write(output / 'commands.json', commands)
    receipt = {'preparation_version': 1, 'status': 'prepared_no_execution', 'gpu_used': False,
               'study_file_sha256': file_sha256(study_path), 'protocol_file_sha256': file_sha256(protocol_path),
               'candidate_file_sha256': file_sha256(candidates_path), 'gates': len(gates),
               'measurement_jobs': len(jobs), 'warmup_rollouts': len(jobs) * protocol['warmup_runs'],
               'confidence_policy_still_required': not commands['confidence_or_learned_candidates_supplied'],
               'files': {str(p.relative_to(output)): file_sha256(p) for p in output.rglob('*') if p.is_file()}}
    _write(output / 'preparation.json', receipt)
    return receipt
