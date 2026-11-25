"""Immutable measurement definitions and actual policy-run artifact provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from adaptive_point4d.cost_objective import RUNTIME_SCOPE, timing_definition_hash
from adaptive_point4d.runner import policy_contract

ROOT = Path(__file__).resolve().parents[2]
CALLBACK_SETTINGS = {'version': 1, 'raw_pass_npz': True, 'pass_metadata_json': True,
                     'events_jsonl': True, 'flush_events': True, 'update_accepted_pass_metadata': True}


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_measurement_protocol(path_or_dict):
    value = json.loads(Path(path_or_dict).read_text()) if not isinstance(path_or_dict, dict) else dict(path_or_dict)
    if set(value) != {'schema_version', 'kind', 'repeat_seeds', 'warmup_runs'}:
        raise ValueError('Measurement protocol must declare only version, kind, repeat_seeds and warmup_runs')
    if value.get('schema_version') == 2 and value.get('kind') == 'policy_measurement_protocol_single_pass_v2':
        if (value['repeat_seeds'] != [0] or type(value['repeat_seeds'][0]) is not int
                or type(value['warmup_runs']) is not int or value['warmup_runs'] != 0):
            raise ValueError('Single-pass protocol requires seed zero, one measurement and zero warmups')
        return value
    if value.get('schema_version') != 1 or value.get('kind') != 'policy_measurement_protocol_v1':
        raise ValueError('Expected legacy v1 or explicit single-pass v2 measurement protocol')
    seeds = value['repeat_seeds']
    if not isinstance(seeds, list) or len(seeds) != 3 or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError('Measurement protocol requires three nonnegative repeat seeds')
    if type(value['warmup_runs']) is not int or value['warmup_runs'] < 1:
        raise ValueError('Measurement protocol requires at least one separate warmup rollout')
    return value


def build_effective_config(config_id, policy_name, policy_config, protocol, manifest_version='0.2',
                           threshold=None, allow_untuned=False):
    from types import SimpleNamespace
    if not isinstance(config_id, str) or not config_id:
        raise ValueError('config_id must be nonempty')
    if manifest_version not in ('0.1', '0.2', '0.3') or not isinstance(policy_config, dict):
        raise ValueError('Explicit manifest version and policy configuration are required')
    protocol = load_measurement_protocol(protocol)
    contract = policy_contract(policy_name, SimpleNamespace(manifest_version=manifest_version,
                               lengths=([32,48,64,80,96,128] if manifest_version == '0.3' else
                                        [32,48,64] if manifest_version == '0.2' else [48,64])))
    artifact = {}
    if policy_name == 'learned_direct':
        path = Path(policy_config['scheduler_path'])
        if not path.is_absolute():
            path = ROOT / path
        artifact = {'scheduler_file_sha256': file_sha256(path)}
    return {'schema_version': 1, 'kind': 'effective_policy_configuration_v1',
            'config_id': config_id, 'policy_name': policy_name,
            'decision_timing': 'inspect_and_retry' if policy_name.endswith('_extend') or policy_name.startswith('verification_') else 'direct',
            'manifest_version': manifest_version, 'policy_contract': contract,
            'policy_config': policy_config, 'threshold_override': threshold,
            'allow_untuned': bool(allow_untuned), 'measurement_protocol': protocol,
            'tracker_settings': {'overlap': 8, 'overlap_strategy': 'smooth', 'image_hw': [294, 518]},
            'callback_settings': CALLBACK_SETTINGS, 'runtime_scope': RUNTIME_SCOPE,
            'timing_definition_sha256': timing_definition_hash(), **artifact}


def _files(root):
    root = Path(root)
    paths = sorted((root / 'src/adaptive_point4d').glob('*.py'))
    paths += [root / p for p in ('scripts/run_policy.py', 'scripts/evaluate.py', 'configs/upstream.json',
                                 'configs/policy_defaults.json', 'configs/cost_objective.json', 'pyproject.toml')]
    return {str(path.relative_to(root)): file_sha256(path) for path in sorted(set(paths))}


def _source_fields(root):
    files = _files(root)
    callback_files = {name: files[name] for name in ('src/adaptive_point4d/measurement_provenance.py', 'scripts/run_policy.py')}
    scorer_files = {name: files[name] for name in ('src/adaptive_point4d/metrics.py', 'src/adaptive_point4d/contracts.py', 'scripts/evaluate.py')}
    return {'files': files, 'runner_source_sha256': canonical_sha256(files),
            'callback_signature': canonical_sha256({'settings': CALLBACK_SETTINGS, 'files': callback_files}),
            'scoring_protocol_sha256': canonical_sha256({'kind': 'score_chunk_result-defaults-v1', 'files': scorer_files}),
            'timing_definition_sha256': timing_definition_hash()}


def source_snapshot(root=ROOT, require_clean=True):
    root = Path(root)
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip()
    if re.fullmatch('[0-9a-f]{40}', revision) is None or (require_clean and dirty):
        raise ValueError('Comparable measurement requires a clean full Git source revision')
    return {'source_revision': revision, 'clean': not bool(dirty), **_source_fields(root)}


def verify_source_snapshot(saved, root=ROOT):
    """Verify actual working sources and each file against the recorded Git tree."""
    root = Path(root)
    if saved.get('clean') is not True or re.fullmatch('[0-9a-f]{40}', str(saved.get('source_revision'))) is None:
        raise ValueError('Run source provenance is dirty or lacks a full revision')
    expected = _source_fields(root)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError('Run source/callback/scorer/timing fingerprints do not match current audited code')
    for relative, expected_sha in expected['files'].items():
        content = subprocess.check_output(['git', '-C', str(root), 'show', saved['source_revision'] + ':' + relative])
        if hashlib.sha256(content).hexdigest() != expected_sha:
            raise ValueError('Recorded clean source differs from its actual Git commit tree')
    return expected


def input_signature(input_info, frame_ids, query_ids, query_uv, image_hw):
    required = ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256')
    if any(not isinstance(input_info.get(k), str) for k in required):
        raise ValueError('Actual processed input hashes are required')
    return canonical_sha256({**{key: input_info[key] for key in required},
        'frame_ids': np.asarray(frame_ids).tolist(), 'query_ids': np.asarray(query_ids).tolist(),
        'query_uv': np.asarray(query_uv).tolist(), 'image_hw': list(image_hw)})


class PolicyArtifactJournal:
    """The identical on_pass/on_event callbacks used for warmup and measurement."""
    def __init__(self, output, query_uv, query_ids, frame_ids):
        self.output = Path(output)
        self.raw_dir = self.output / 'passes'
        self.raw_dir.mkdir(parents=True)
        self.uv, self.ids, self.frames = query_uv, query_ids, frame_ids

    def on_pass(self, number, chunk, entry):
        with (self.raw_dir / f'pass-{number:04d}.npz').open('xb') as stream:
            np.savez_compressed(stream, traj_global=chunk.traj_global, pred_local=chunk.pred_local,
                                conf=chunk.confidence, query_uv=self.uv, query_ids=self.ids,
                                model_frame_ids=np.arange(chunk.start, chunk.end + 1),
                                frame_ids=self.frames[chunk.start:chunk.end + 1])
        write_json(self.raw_dir / f'pass-{number:04d}.json', entry)

    def on_event(self, event):
        if event['event'] == 'decision_committed':
            path = self.raw_dir / f"pass-{event['accepted_pass_index']:04d}.json"
            metadata = json.loads(path.read_text())
            metadata['accepted'] = True
            write_json(path, metadata)
        with (self.output / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
            stream.flush()
