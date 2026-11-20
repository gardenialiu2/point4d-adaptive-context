"""CPU decision-time features from strictly scoped three-way raw passes.

Direct features use the last shared-prefix pass. Inspect/extend features use
only branch_48/pass_000. This module never follows any branch JSON references,
loads labels, or opens a 32/64 candidate or a continuation prediction file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from adaptive_point4d.contracts import (
    ChunkResult, ChunkWindow, SequenceManifest, validate_chunk_result,
)
from adaptive_point4d.features import extract_confidence_features
from adaptive_point4d.paired_runner import aggregate_pass_costs

ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _completion(events, stage, index):
    matches = [event for event in events if event.get('event') == 'pass_completed'
               and event.get('stage') == stage and event.get('pass_index') == index]
    if len(matches) != 1:
        raise ValueError(f'need exactly one pass_completed event for {stage}[{index}]')
    event = matches[0]
    for key in ('input_state_id', 'output_state_id'):
        if not isinstance(event.get(key), str) or not event[key]:
            raise ValueError(f'missing actual state IDs for {stage}[{index}]')
    return event


def _scoped_result(triple_dir, run, manifest, entry, event, *, stage, index, availability):
    # Enforce exact collector stage/index paths before opening prediction data.
    # A redirected ledger must not turn a future branch into a permitted source.
    expected_name = f'{stage}/pass_{index:03d}.npz'
    if entry.get('raw_output') != expected_name:
        raise ValueError(f'allowed raw pass must be {expected_name}')
    raw_path = (triple_dir / expected_name).resolve()
    if not raw_path.is_relative_to(triple_dir):
        raise ValueError('raw pass escapes the triple directory')
    ids = run.get('source_frame_ids')
    if (not isinstance(ids, list) or not ids
            or any(type(value) is not int for value in ids)
            or ids != list(range(ids[0], ids[0] + len(ids)))
            or ids != manifest.frame_ids):
        raise ValueError('run and manifest need identical consecutive source frame IDs')
    source_ids = np.asarray(ids, dtype=np.int64)
    start, end = entry['model_start'], entry['model_end']
    if (type(start) is not int or type(end) is not int or not 0 <= start <= end < len(ids)
            or entry.get('length') != end - start + 1):
        raise ValueError('invalid raw pass model span')
    if entry['length'] != 48 or entry.get('terminal') is not False:
        raise ValueError('allowed prefix and standard candidate must be full nonterminal 48-frame passes')
    frames = source_ids[start:end + 1]
    if (entry.get('start'), entry.get('end')) != (int(frames[0]), int(frames[-1])):
        raise ValueError('ledger source/model frame mapping differs')
    if (event.get('start'), event.get('end')) != (entry['start'], entry['end']):
        raise ValueError('event and ledger pass windows differ')
    if event.get('costs') != entry['costs']:
        raise ValueError('event and ledger pass costs differ')
    if entry.get('input_state_id') is not None and entry['input_state_id'] != event['input_state_id']:
        raise ValueError('event and ledger input states differ')
    with np.load(raw_path, allow_pickle=False) as raw:
        if not np.array_equal(raw['frame_ids'], frames):
            raise ValueError('raw pass source frame IDs differ from ledger')
        if not np.array_equal(raw['model_frame_ids'], np.arange(start, end + 1)):
            raise ValueError('raw pass model frame IDs differ from ledger')
        traj = np.array(raw['traj_global'], copy=True)
        confidence = np.array(raw['confidence'], copy=True)
    role = 'candidate' if availability == 'standard_pass' else 'fixed'
    result = ChunkResult(
        result_version='0.2', sequence_id=manifest.sequence_id,
        state_id=event['output_state_id'], config_id=f'triple_feature_scope:{availability}',
        length=entry['length'], overlap=manifest.overlap,
        candidate_start=entry['start'], candidate_end=entry['end'], terminal=False,
        frame_ids=frames.tolist(), query_ids=[query.query_id for query in manifest.queries],
        trajectories_global=traj, confidence=confidence,
        windows=[ChunkWindow(entry['start'], entry['end'], entry['length'], role, False)],
        costs=aggregate_pass_costs([SimpleNamespace(costs=entry['costs'])]),
        coordinate_frame=manifest.coordinate_frame, input_state_id=event['input_state_id'],
        optional_signals={'model_frame_ids': list(range(start, end + 1)), 'raw_pass_scope': availability},
    )
    validate_chunk_result(result)
    return result, {'raw_output': expected_name, 'raw_sha256': _sha(raw_path),
                    'input_state_id': event['input_state_id'], 'output_state_id': event['output_state_id'],
                    'source_start': entry['start'], 'source_end': entry['end'],
                    'model_start': start, 'model_end': end, 'costs': dict(entry['costs'])}


def export_triple_features(triple_output, output, *, config=ROOT / 'configs/policy_defaults.json'):
    """Export confidence-v1 at each legal availability stage, never fit a policy."""
    triple_dir, output = Path(triple_output).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    index_path = output / 'export.json'
    index = {'schema_version': 2, 'status': 'started', 'triple_output': str(triple_dir),
             'ground_truth_loaded': False, 'continuation_predictions_loaded': False,
             'branch_32_predictions_loaded': False, 'branch_64_predictions_loaded': False,
             'scope': 'last shared-prefix raw pass for direct; first branch_48 raw candidate for extend',
             'cost_scope': 'selected raw pass only; full three-way execution costs remain in collection run.json'}
    _write(index_path, index)
    try:
        run = _read(triple_dir / 'run.json')
        if run.get('status') != 'completed' or run.get('dry_run') is True:
            raise ValueError('feature export requires completed non-dry-run triple collection')
        manifest = SequenceManifest.from_dict(run['sequence_manifest'])
        if manifest.manifest_version != '0.2' or list(manifest.lengths) != [32, 48, 64]:
            raise ValueError('triple feature export requires explicit v0.2 lengths [32,48,64]')
        # Read identities only. Do not call load_triple_record: it recursively
        # opens every branch, including predictions unavailable at a decision.
        triple = _read(triple_dir / 'triple_record.json')
        if triple.get('triple_version') != '0.2':
            raise ValueError('triple record version differs from manifest')
        incoming = run.get('incoming_state_id')
        if (not isinstance(incoming, str) or not incoming
                or triple.get('incoming_state_id') != incoming):
            raise ValueError('run and triple incoming state IDs differ or are missing')
        query_ids = [query.query_id for query in manifest.queries]
        if triple.get('query_ids') != query_ids or triple.get('sequence_id') != manifest.sequence_id:
            raise ValueError('run and triple sequence/query identities differ')
        if not isinstance(triple.get('triple_id'), str) or not triple['triple_id']:
            raise ValueError('missing actual triple_id')
        ledger = _read(triple_dir / 'pass_ledger.json')
        if not ledger.get('shared_prefix') or not ledger.get('branch_48'):
            raise ValueError('triple ledger lacks the two required allowed passes')
        events = [json.loads(line) for line in (triple_dir / 'events.jsonl').read_text().splitlines() if line.strip()]
        prefix_index = len(ledger['shared_prefix']) - 1
        previous_event = _completion(events, 'shared_prefix', prefix_index)
        standard_event = _completion(events, 'branch_48', 0)
        if previous_event['output_state_id'] != incoming or standard_event['input_state_id'] != incoming:
            raise ValueError('allowed pass events do not share the actual incoming state')
        if ledger['branch_48'][0]['model_start'] != ledger['shared_prefix'][-1]['model_end'] - 7:
            raise ValueError('first 48 candidate does not start at the shared-prefix handoff')
        config_path = Path(config).resolve()
        cfg = _read(config_path)
        low, quantile = cfg['low_confidence_threshold'], cfg['lower_quantile']
        if (cfg.get('threshold_tuned') is not False or isinstance(low, bool) or isinstance(quantile, bool)
                or not np.isfinite(low) or not np.isfinite(quantile) or not 0 <= quantile <= 1):
            raise ValueError('export needs finite declared threshold/quantile and threshold_tuned=false')
        feature_config = {'config_version': cfg.get('config_version'),
                          'low_confidence_threshold': float(low), 'lower_quantile': float(quantile),
                          'threshold_tuned': False, 'config_sha256': _sha(config_path),
                          'confidence_semantics': 'uncalibrated Point4D score, not a probability',
                          'tuning_status': 'fixed untuned feature placeholder; no labels or continuation used',
                          'policy_status': 'feature export only; no three-way confidence thresholds or learned policy fitted'}
        _write(output / 'feature_config.json', feature_config)
        index.update(triple_id=triple['triple_id'], sequence_id=manifest.sequence_id,
                     incoming_state_id=incoming, query_ids=query_ids, feature_config='feature_config.json', stages={})
        sources = [('previous_accepted', 'shared_prefix', prefix_index, ledger['shared_prefix'][-1], previous_event),
                   ('standard_pass', 'branch_48', 0, ledger['branch_48'][0], standard_event)]
        for availability, stage, pass_index, entry, event in sources:
            result, provenance = _scoped_result(triple_dir, run, manifest, entry, event,
                                                stage=stage, index=pass_index, availability=availability)
            folder = output / availability
            folder.mkdir()
            _write(folder / 'chunk_result.json', result.to_dict())
            features = extract_confidence_features(result, availability, low_threshold=float(low),
                                                   lower_quantile=float(quantile))
            _write(folder / 'features.json', features.to_dict())
            index['stages'][availability] = {
                **provenance, 'decision_incoming_state_id': incoming,
                'chunk_result': f'{availability}/chunk_result.json', 'features': f'{availability}/features.json'}
        index['status'] = 'completed'
        _write(index_path, index)
        return index
    except Exception as error:
        index.update(status='failed', error_type=type(error).__name__, error=str(error))
        _write(index_path, index)
        raise
