"""Audit actual policy artifacts before validation-only budget selection.

This adapter reads the complete frozen study, actual validation RGB bytes, raw
attempt journals, tracks, and scored results. It recomputes the existing scorer;
it neither fits a policy nor changes the predeclared objective.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import uuid

import numpy as np

from adaptive_point4d.contracts import ChunkResult, GroundTruth, PolicyDecision, SequenceManifest
from adaptive_point4d.cost_objective import RUNTIME_SCOPE, select_validation_policy
from adaptive_point4d.input_bridge import _rgb_listing, validate_study_declaration
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.measurement_provenance import (
    build_effective_config, canonical_sha256, file_sha256, input_signature,
    load_measurement_protocol, verify_source_snapshot, write_json,
)
from adaptive_point4d.metrics import score_chunk_result
from adaptive_point4d.paired_runner import validate_execution_inputs


def _read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + x)))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _kind(value, kind):
    _require(type(value.get('schema_version')) is int and value['schema_version'] == 1 and value.get('kind') == kind,
             'Expected ' + kind + ' schema_version=1')


def _resolve(base, value):
    _require(isinstance(value, str) and bool(value), 'Artifact path must be nonempty')
    return (Path(base) / value).resolve()


def _reference(base, value):
    _require(isinstance(value, dict) and set(value) == {'path', 'sha256'}, 'Expected immutable artifact path/sha256 reference')
    path = _resolve(base, value['path'])
    _require(file_sha256(path) == value['sha256'], 'Frozen artifact SHA256 differs: ' + str(path))
    return path


def _same_array(actual, expected, name):
    _require(np.array_equal(actual, expected, equal_nan=True) if np.asarray(actual).dtype.kind in 'fc' else np.array_equal(actual, expected),
             'Artifact array mismatch: ' + name)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _hardware(raw):
    _require(raw.get('backend_kind') == 'point4d_cuda' and raw.get('frozen') is True,
             'Comparison requires actual frozen Point4D CUDA model provenance')
    gpu_uuid = raw.get('gpu_uuid')
    _require(isinstance(gpu_uuid, str) and gpu_uuid.startswith('GPU-'), 'Actual GPU UUID is required')
    try:
        _require(gpu_uuid == 'GPU-' + str(uuid.UUID(gpu_uuid[4:])), 'GPU UUID must be normalized')
    except (ValueError, AttributeError) as error:
        raise ValueError('Actual GPU UUID is required') from error
    for key in ('gpu', 'torch_version', 'cuda_version', 'precision'):
        _require(isinstance(raw.get(key), str) and bool(raw[key]), 'Missing actual hardware/software provenance: ' + key)
    _require(type(raw.get('gpu_total_memory_bytes')) is int and raw['gpu_total_memory_bytes'] > 0,
             'Actual GPU memory capacity is required')
    _require(re.fullmatch('[0-9a-f]{64}', str(raw.get('checkpoint_sha256'))) is not None,
             'Actual checkpoint SHA256 is required')
    return {'gpu_name': raw['gpu'], 'gpu_uuid': gpu_uuid, 'gpu_total_memory_bytes': raw['gpu_total_memory_bytes'],
            **{key: raw[key] for key in ('torch_version', 'cuda_version', 'precision')}}


def _audit_journal(folder, passes, decisions, costs, uv, ids, frames, *, identity, failure=False, result=None):
    """Check every attempted raw pass, including rejected candidates and failures."""
    folder = Path(folder)
    event_path = folder / 'events.jsonl'
    _require(event_path.is_file(), 'Missing actual callback event journal')
    events = [_read_line(line) for line in event_path.read_text().splitlines()]
    inferred = [event for event in events if event['event'] == 'pass_inferred']
    started = [event for event in events if event['event'] == 'pass_started']
    committed = [event for event in events if event['event'] == 'decision_committed']
    failed = [event for event in events if event['event'] == 'pass_failed']
    _require(len(passes) == len(inferred), 'Raw completed-pass ledger differs from callback journal')
    _require([e['pass_index'] for e in started] == list(range(len(started))), 'Attempt indices must be contiguous')
    _require(len(started) == len(passes) + int(bool(failed)), 'Attempted compute was omitted from pass journal')
    _require(len(failed) == int(failure), 'Failed execution requires one retained failed attempt')
    _require(committed == [{'event': 'decision_committed', **entry} for entry in decisions], 'Committed decision journal differs')
    selected = {event['accepted_pass_index'] for event in committed}
    _require(len(selected) == len(decisions), 'An accepted pass cannot be reused by multiple decisions')
    previous_index, previous_end, previous_state = -1, None, None
    policy = identity['policy']; contract = identity['policy_contract']; seed = identity['seed']
    learned_history = []
    if policy == 'learned_direct':
        from adaptive_point4d.scheduler import load_scheduler, choose_length
        policy_config = identity['effective_config']['policy_config']
        model_path = Path(policy_config['scheduler_path'])
        if not model_path.is_absolute():
            model_path = Path(__file__).resolve().parents[2] / model_path
        _require(file_sha256(model_path) == identity['effective_config']['scheduler_file_sha256'], 'Frozen scheduler weights changed')
        learned_model = load_scheduler(model_path)
    mode = 'extend' if identity['effective_config']['decision_timing'] == 'inspect_and_retry' else 'direct'
    for step, decision in enumerate(decisions):
        index = decision['accepted_pass_index']
        _require(type(index) is int and previous_index < index < len(passes)
                 and decision['decision_index'] == step, 'Accepted pass order/progress differs')
        incoming = decision['input_state_id']
        detail = decision['decision']; PolicyDecision.from_dict(detail)
        _require(detail['policy_name'] == policy and detail['sequence_id'] == identity['sequence_id']
                 and detail['policy_version'] == contract['policy_version'] and detail['feature_version'] == 'confidence-v1'
                 and detail['mode'] == mode, 'Decision policy/sequence/version/feature contract differs from actual frozen run')
        _require(detail['state_id'] == incoming, 'Decision feature state differs from incoming snapshot')
        _require(previous_state is not None or incoming == f"{identity['sequence_id']}:initial:seed-{seed}",
                 'Initial decision state identity differs')
        _require(previous_state is None or incoming == previous_state, 'Policy retry mutated the shared incoming state')
        start = 0 if previous_end is None else previous_end - 7
        forced_terminal = mode == 'extend' and len(frames) - start <= (32 if contract['three_way'] else 48)
        if forced_terminal:
            _require(detail['action'] == 'accept' and detail['seed'] is None, 'Terminal standard pass decision differs')
        elif policy.startswith('random_'):
            step_seed = int(np.random.SeedSequence([seed, step]).generate_state(1)[0])
            menu = (['shorten', 'accept', 'extend'] if contract['three_way'] else ['accept', 'extend']) if mode == 'extend' else contract['candidate_lengths']
            action = np.random.default_rng(step_seed).choice(menu).item()
            _require(detail['seed'] == step_seed and detail['action'] == action, 'Frozen random policy seed/action differs')
        else:
            _require(detail['seed'] is None, 'Deterministic policy cannot claim a different seed')
            if policy.startswith('fixed_'):
                _require(detail['action'] == int(policy.rsplit('_', 1)[1]), 'Fixed policy executed a different context length')
            elif policy == 'learned_direct':
                if previous_index == -1:
                    _require(detail['action'] == 48 and decision.get('features') is None, 'Learned policy must bootstrap at48 without future confidence')
                else:
                    prior = passes[previous_index]
                    with np.load(folder/'passes'/f'pass-{previous_index:04d}.npz', allow_pickle=False) as raw:
                        values = np.asarray(raw['conf'], dtype=float)
                        values = values[np.isfinite(values)]
                    _require(values.size > 0, 'Missing completed-chunk confidence')
                    features = {'confidence_median':float(np.median(values)),
                        'confidence_lower_quantile':float(np.quantile(values,policy_config.get('lower_quantile',.25))),
                        'low_confidence_fraction':float(np.mean(values < policy_config.get('low_confidence_threshold',.5)))}
                    learned_history.append({**features,'chosen_length':prior['window']['length']})
                    row = {**features,'previous_chunks':learned_history[-3:-1]}
                    expected_action = choose_length(learned_model,row,policy_config.get('model_name'))
                    _require(detail['action'] == expected_action, 'Learned action differs from frozen weights and causal accepted history')
                    _require(isinstance(decision.get('features'),dict) and all(decision['features'].get(k)==v for k,v in features.items()),
                             'Saved learned features differ from completed raw pass')
        _require(all(entry['input_state_id'] == incoming and entry['window']['model_start'] == start
                     for entry in passes[previous_index + 1:index + 1]), 'Retries must share the untouched incoming snapshot/window')
        attempted = passes[previous_index + 1:index + 1]
        if detail['mode'] == 'direct':
            _require(len(attempted) == 1 and attempted[0]['stage'] == 'direct'
                     and attempted[0]['requested_length'] == detail['action']
                     and detail['availability'] == 'previous_accepted' and decision['standard_pass_index'] is None,
                     'Direct policy read a candidate or executed a different action')
        else:
            retry = {'accept': None, 'shorten': 32, 'extend': 64}[detail['action']]
            _require(detail['availability'] == 'standard_pass' and attempted[0]['stage'] == 'standard'
                     and attempted[0]['requested_length'] == 48 and decision['standard_pass_index'] == previous_index + 1
                     and len(attempted) == (1 if retry is None else 2), 'Inspect/retry standard48 attempt omitted')
            if retry is not None:
                _require(attempted[-1]['requested_length'] == retry and
                         attempted[-1]['stage'] == ('extension' if retry == 64 else 'shortening'), 'Rejected48 plus selected retry was not retained')
        _require(decision['accepted_model_endpoint'] == passes[index]['window']['model_end'], 'Accepted endpoint differs')
        previous_index, previous_end, previous_state = index, passes[index]['window']['model_end'], passes[index]['output_state_id']
    stitched = np.full((len(frames), len(ids), 3), np.nan, np.float32) if result is not None else None
    confidence = np.full((len(frames), len(ids)), np.nan, np.float32) if result is not None else None
    windows = []
    allocated, reserved, runtime = [], [], []
    expected_files = set()
    for index, entry in enumerate(passes):
        _require(entry['pass_index'] == index and entry['accepted'] == (index in selected), 'Accepted/rejected pass ledger mismatch')
        _require({k: v for k, v in inferred[index].items() if k not in ('event', 'accepted')} ==
                 {k: v for k, v in entry.items() if k != 'accepted'}, 'Raw inferred-pass metadata mismatch')
        stem = f'pass-{index:04d}'
        metadata, archive = folder / 'passes' / (stem + '.json'), folder / 'passes' / (stem + '.npz')
        expected_files.update((metadata.name, archive.name))
        _require(_read(metadata) == entry, 'Saved raw pass metadata differs from execution ledger')
        window = entry['window']; a, b = window['model_start'], window['model_end']
        _require(all(started[index].get(key) == entry.get(key) for key in
                     ('pass_index', 'stage', 'requested_length', 'input_state_id')), 'Started/inferred attempt identities differ')
        _require(type(a) is int and type(b) is int and 0 <= a <= b < len(frames)
                 and window['length'] == b - a + 1, 'Raw pass window is invalid')
        requested = entry['requested_length']
        allowed = set(contract.get('candidate_lengths', ())) | {32, 48, 64}
        _require(type(requested) is int and requested in allowed
                 and b == min(a + requested, len(frames)) - 1
                 and window['terminal'] is (b - a + 1 < requested), 'Raw pass requested/terminal window differs')
        _require(window['source_start'] == int(frames[a]) and window['source_end'] == int(frames[b]), 'Raw source-frame mapping differs')
        with np.load(archive, allow_pickle=False) as raw:
            _require(set(raw.files) == {'traj_global', 'pred_local', 'conf', 'query_uv', 'query_ids', 'model_frame_ids', 'frame_ids'},
                     'Unexpected raw pass arrays')
            for key, value in [('query_uv', uv), ('query_ids', ids), ('frame_ids', frames[a:b + 1]),
                               ('model_frame_ids', np.arange(a, b + 1))]:
                _same_array(raw[key], value, 'raw ' + key)
            _require(raw['traj_global'].shape == raw['pred_local'].shape == (b - a + 1, len(ids), 3)
                     and raw['conf'].shape == (b - a + 1, len(ids)), 'Raw pass trajectory/confidence shapes differ')
            if entry['accepted'] and result is not None:
                windows.append({'start': int(frames[a]), 'end': int(frames[b]), 'length': b - a + 1,
                                'role': 'fixed', 'terminal': window['terminal']})
                # The pinned backend uses smooth blending; this verifies saved
                # selected tracks against every raw selected pass without rerunning
                # inference or scoring separate windows.
                for local, frame in enumerate(range(a, b + 1)):
                    if np.isnan(stitched[frame, 0, 0]):
                        stitched[frame], confidence[frame] = raw['traj_global'][local], raw['conf'][local]
                    else:
                        weight = local / 7
                        stitched[frame] = (1 - weight) * stitched[frame] + weight * raw['traj_global'][local]
                        confidence[frame] = (1 - weight) * confidence[frame] + weight * raw['conf'][local]
        raw_cost = entry['costs']
        _require(raw_cost.get('measured') is True and _positive(raw_cost.get('runtime_s')) and raw_cost.get('n_passes') == 1,
                 'Raw pass needs actual measured CUDA costs')
        runtime.append(raw_cost['runtime_s'])
        allocated.append(raw_cost['peak_cuda_allocated_bytes']); reserved.append(raw_cost['peak_cuda_reserved_bytes'])
    actual_files = {path.name for path in (folder / 'passes').iterdir() if path.is_file()}
    _require(actual_files == expected_files, 'Unaccounted or missing raw pass artifacts')
    if not failure:
        _require(previous_index == len(passes) - 1 and previous_end == len(frames) - 1, 'Completed ledger omitted attempts or final video endpoint')
        _require(costs.get('runtime_scope') == RUNTIME_SCOPE and costs.get('measured') is True and _positive(costs.get('runtime_s')),
                 'Legacy/unmeasured timing scope cannot enter validation')
        _require(costs['n_passes'] == len(passes) and costs['n_accepted_passes'] == len(selected)
                 and costs['n_rejected_passes'] == len(passes) - len(selected), 'Rejected/selected pass cost ledger differs')
        _require(math.isclose(sum(runtime), costs['inference_pass_seconds'], rel_tol=1e-12, abs_tol=1e-9), 'All attempted pass runtimes must be charged')
        _require(costs['runtime_s'] + 1e-9 >= sum(runtime) and costs['orchestration_wall_seconds'] == costs['runtime_s'],
                 'Full execution wall time omitted attempted inference')
        _require(costs['peak_cuda_allocated_bytes'] == max(allocated)
                 and costs['peak_cuda_reserved_bytes'] == max(reserved), 'Peak memory must cover every rejected/accepted pass')
        if result is not None:
            _same_array(stitched, result.trajectories_global, 'selected raw-pass stitched trajectory')
            _same_array(confidence, result.confidence, 'selected raw-pass stitched confidence')
            _require(result.state_id == previous_state and [w.to_dict() for w in result.windows] == windows,
                     'Selected windows/state do not match raw accepted pass ledger')
    return {'events_sha256': file_sha256(event_path), 'raw_files_sha256': {
        path.name: file_sha256(path) for path in sorted((folder / 'passes').iterdir())}}


def _read_line(line):
    return json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite event JSON: ' + x)))


def _audit_warmups(folder, run, protocol, uv, ids, frames):
    warmups = run.get('warmup_records')
    _require(isinstance(warmups, list) and run.get('warmup_runs') == protocol['warmup_runs'], 'Missing frozen warmup protocol')
    _require(len(warmups) == protocol['warmup_runs'],
             'Every measured execution requires the declared same-config warmup count')
    receipts = []
    for index, note in enumerate(warmups):
        _require(note.get('output') == f'warmup-{index:02d}', 'Warmup order/path differs')
        warmup_path = folder / note['output'] / 'run.json'
        warmup = _read(warmup_path)
        _require(warmup.get('status') == 'completed' and warmup.get('measurement_phase') == 'warmup'
                 and warmup.get('costs') == note.get('costs'), 'Invalid separate warmup result')
        _require(all(warmup.get(key) == run.get(key) for key in ('config_id', 'policy', 'seed', 'sequence_id', 'policy_contract', 'effective_config',
                     'config_sha256', 'measurement_protocol_sha256'))
                 and warmup.get('fresh_tracker_session') is True and warmup.get('rng_reset_before_execution') is True,
                 'Warmup must use the identical policy/config/seed, fresh session and RNG reset')
        receipt = _audit_journal(warmup_path.parent, warmup['passes'], warmup['decisions'], warmup['costs'], uv, ids, frames, identity=warmup)
        receipts.append({'run_sha256': file_sha256(warmup_path), **receipt})
    actual = {p.name for p in folder.glob('warmup-*')}
    expected = {f'warmup-{index:02d}' for index in range(len(warmups))}
    _require(actual == expected, 'Unaccounted/missing warmup attempts')
    return receipts


def _validation_input(entry, scorer_hash):
    paths = entry['resolved_paths']
    manifest = SequenceManifest.from_dict(entry['loaded_sequence_manifest'])
    images, uv, ids, frames, info = load_inputs(paths['runner_manifest'])
    validate_execution_inputs(images, uv, ids, frames, manifest)
    bridge = info['spec']['input_bridge']
    for key in ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256'):
        _require(info[key] == bridge[key], 'Actual validation RGB/query hashes differ from frozen bridge')
    _, listing, selected = _rgb_listing(info['source_path'], frames.tolist(), bridge['source_image_hw'])
    _require(canonical_sha256(listing) == bridge['source_rgb_listing_sha256'] and
             canonical_sha256(selected) == bridge['source_rgb_identity_sha256'], 'Actual source RGB byte/listing identities differ from frozen bridge')
    truth = GroundTruth.from_dict(_read(paths['ground_truth']))
    _require(truth.sequence_id == manifest.sequence_id and truth.coordinate_frame == manifest.coordinate_frame
             and truth.frame_ids == manifest.frame_ids and truth.query_ids == ids.tolist(), 'Ground-truth frames/query/coordinates differ')
    valid = truth.valid & np.isfinite(truth.trajectories).all(axis=-1)
    _require(int(valid.sum()) > 0, 'Validation video has no valid finite annotated observations')
    signature = input_signature(info, frames, ids, uv, images.shape[1:3])
    evaluation = canonical_sha256({'ground_truth_sha256': entry['ground_truth']['sha256'],
        'sequence_manifest_sha256': entry['sequence_manifest']['sha256'], 'scoring_protocol_sha256': scorer_hash,
        'frame_ids': frames.tolist(), 'query_ids': ids.tolist(), 'coordinate_frame': manifest.coordinate_frame,
        'scale_convention': 'score_chunk_result default one whole-video median scale'})
    return {'manifest': manifest, 'uv': uv, 'ids': ids, 'frames': frames, 'info': info, 'truth': truth,
            'valid': valid, 'input_signature': signature, 'evaluation_signature': evaluation}


def audit_validation_artifacts(plan_path, runs_index_path):
    """Return (canonical records, audit receipt). No selection data is accepted by declaration alone."""
    plan_path, index_path = Path(plan_path).resolve(), Path(runs_index_path).resolve()
    plan, index = _read(plan_path), _read(index_path)
    _kind(plan, 'validation_artifact_plan_v1'); _kind(index, 'policy_run_artifact_index_v1')
    study_path = _reference(plan_path.parent, plan['study_manifest'])
    protocol_path = _reference(plan_path.parent, plan['measurement_protocol'])
    study = validate_study_declaration(study_path)
    protocol = load_measurement_protocol(protocol_path)
    entries = {e['sequence_id']: e for e in study['sequences'] if e['split'] == 'val'}
    configs = {}
    for candidate in plan['configs']:
        effective = candidate['effective_config']; config_id = candidate['config_id']
        _require(config_id not in configs and config_id == effective['config_id'], 'Duplicate/mismatched config ID')
        rebuilt = build_effective_config(config_id, effective['policy_name'], effective['policy_config'], protocol,
                                        effective['manifest_version'], effective['threshold_override'], effective['allow_untuned'])
        _require(effective == rebuilt and candidate['config_sha256'] == canonical_sha256(effective), 'Frozen effective configuration differs')
        _require(not effective['allow_untuned'] and not effective['policy_name'].startswith('verification_'),
                 'Diagnostic/scripted policies cannot be validation candidates')
        if effective['policy_name'].startswith('confidence_'):
            _require(effective['policy_config'].get('threshold_tuned') is True and
                     (effective['threshold_override'] is None or effective['threshold_override'] == effective['policy_config']['low_confidence_threshold']),
                     'Confidence policy needs an immutable tuned configuration')
        configs[config_id] = candidate
    _require(plan.get('reference_config_id') in configs and
             configs[plan['reference_config_id']]['effective_config']['policy_name'] == 'fixed_48', 'Fixed48 reference is required')
    expected = {(config_id, sequence_id, repeat) for config_id in configs for sequence_id in entries for repeat in range(3)}
    runs = {}; used_paths = set()
    for item in index['runs']:
        key = (item['config_id'], item['sequence_id'], item['repeat_id'])
        _require(type(item['repeat_id']) is int and key in expected and key not in runs, 'Duplicate/extra or non-validation run index row')
        folder = _resolve(index_path.parent, item['run_dir'])
        _require(folder not in used_paths, 'Run directory reused across measurement grid')
        used_paths.add(folder); runs[key] = (folder, item)
    _require(set(runs) == expected, 'Missing complete config × validation video × three-repeat measurement grid')
    records, receipts, inputs = [], [], {}
    shared_execution = shared_hardware = None
    for (config_id, sequence_id, repeat), (folder, item) in sorted(runs.items()):
        run_path = folder / 'run.json'; run = _read(run_path)
        config = configs[config_id]; effective = config['effective_config']
        source = run.get('source_provenance', {})
        verify_source_snapshot(source)
        _require(run.get('runner_commit') == source['source_revision'] and run.get('runner_dirty') is False,
                 'Runner clean source revision differs')
        _require(run.get('measurement_eligible') is True and run.get('dry_run') is False
                 and run.get('measurement_phase') == 'measurement' and run.get('runtime_scope') == RUNTIME_SCOPE,
                 'Exploratory/legacy/unmeasured run cannot enter validation')
        _require(run.get('fresh_tracker_session') is True and run.get('rng_reset_before_execution') is True,
                 'Measured attempt requires fresh session and RNG reset')
        _require(run.get('execution_backend') == {'kind': 'point4d_cuda', 'measured_backend': True,
                 'class': 'adaptive_point4d.handoff.Point4DBackend'}, 'Synthetic or unknown backend cannot claim measured comparison')
        _require(run.get('measurement_protocol') == protocol and run.get('measurement_protocol_sha256') == canonical_sha256(protocol),
                 'Measurement/warmup protocol differs')
        _require(run.get('repeat_id') == repeat and run.get('seed') == protocol['repeat_seeds'][repeat]
                 and run.get('config_id') == config_id and run.get('policy') == effective['policy_name'], 'Run config/repeat/seed differs')
        _require(run.get('policy_config') == effective['policy_config'] and run.get('allow_untuned') == effective['allow_untuned']
                 and run.get('threshold_override') == effective['threshold_override'], 'Actual policy settings differ from frozen config')
        _require(run.get('tracker_settings') == effective['tracker_settings'], 'Actual tracker settings differ from frozen config')
        _require(run.get('policy_contract') == effective['policy_contract'], 'Actual policy version/menu differs from frozen config')
        config_path = folder / 'effective_config.json'
        _require(_read(config_path) == effective == run.get('effective_config') and run.get('config_sha256') == config['config_sha256']
                 and file_sha256(config_path) == run.get('effective_config_file_sha256'), 'Actual effective config artifact differs')
        hardware = _hardware(run['hardware'])
        _require(run['hardware'].get('upstream_commit') == run.get('upstream_lock', {}).get('commit'), 'Pinned upstream provenance differs')
        execution = {key: source[key] for key in ('source_revision', 'runner_source_sha256', 'callback_signature',
                                                  'timing_definition_sha256', 'scoring_protocol_sha256')}
        execution.update(checkpoint_sha256=run['hardware']['checkpoint_sha256'], warmup_protocol_sha256=canonical_sha256(protocol))
        if shared_execution is None:
            shared_execution, shared_hardware = execution, hardware
        _require(execution == shared_execution and hardware == shared_hardware,
                 'Mixed source/checkpoint/callback/timing/scorer or GPU/software cohort')
        if sequence_id not in inputs:
            inputs[sequence_id] = _validation_input(entries[sequence_id], execution['scoring_protocol_sha256'])
        data = inputs[sequence_id]; manifest = data['manifest']
        _require(run.get('sequence_id') == sequence_id and run.get('split') == 'val'
                 and run.get('sequence_manifest_sha256') == entries[sequence_id]['sequence_manifest']['sha256']
                 and run.get('sequence_manifest') == manifest.to_dict(), 'Actual run sequence contract differs')
        _require(run.get('input_signature') == data['input_signature'], 'Actual run input signature differs')
        for name in ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256'):
            _require(run.get('input', {}).get(name) == data['info'][name], 'Run input bytes/query hashes differ')
        uv, ids, frames = data['uv'], data['ids'], data['frames']
        receipt = {'run_path': str(run_path), 'run_sha256': file_sha256(run_path),
                   'warmups': _audit_warmups(folder, run, protocol, uv, ids, frames)}
        row = {'config_id': config_id, 'config_sha256': config['config_sha256'], 'sequence_id': sequence_id,
               'scene_family_id': manifest.scene_family_id, 'input_signature': data['input_signature'],
               'evaluation_signature': data['evaluation_signature'], 'hardware': hardware,
               'split': 'val', 'repeat_id': repeat, 'seed': protocol['repeat_seeds'][repeat],
               'decision_timing': effective['decision_timing'], 'measurement_phase': 'measurement',
               'measured': True, 'runtime_scope': RUNTIME_SCOPE, 'epe_scope': 'video_mean_epe_m',
               'provenance': {'run_path': str(run_path), 'run_sha256': file_sha256(run_path),
                              'score_path': None, 'score_sha256': None,
                              'runner_source_sha256': source['runner_source_sha256'], 'execution_provenance': execution}}
        score_path = _resolve(index_path.parent, item['score_path']) if item.get('score_path') is not None else None
        if run.get('status') == 'failed':
            _require(run.get('failure_stage') == 'measurement' and bool(run.get('error')),
                     'Preflight failures are not measured policy attempts')
            _require(score_path is None or not score_path.exists(), 'Failed attempt cannot retain a success score')
            failed_folder = folder
            failure_path = folder / 'execution_failure.json'; failure = _read(failure_path)
            _kind(failure, 'policy_execution_failure_v1')
            _require(file_sha256(failure_path) == run.get('execution_failure_sha256') and
                     failure.get('measurement_phase') == 'measurement' and _positive(failure.get('failed_policy_execution_wall_s'))
                     and all(failure.get(key) == run.get(key) for key in ('error_type', 'error', 'partial_costs')),
                     'Actual measured failure artifact differs from run')
            receipt['execution_failure_sha256'] = file_sha256(failure_path)
            event_path = failed_folder / 'events.jsonl'
            events = [_read_line(line) for line in event_path.read_text().splitlines()] if event_path.exists() else []
            errors = [event for event in events if event.get('event') == 'pass_failed']
            if errors:
                _require(len(errors) == 1 and errors[0].get('error') == run['error'] and
                         errors[0].get('error_type') == run.get('error_type'), 'Failed attempt error differs from actual journal')
                passes = [_read(p) for p in sorted((failed_folder / 'passes').glob('*.json'))]
                decisions = [{k: v for k, v in e.items() if k != 'event'} for e in events if e['event'] == 'decision_committed']
                receipt['attempt'] = _audit_journal(failed_folder, passes, decisions, {}, uv, ids, frames, identity=run, failure=True)
            else:
                # A policy or callback may fail outside the inference wrapper.
                # Retain every partial artifact and the actual outer execution
                # failure; it can only make a candidate infeasible, never score.
                receipt['attempt'] = {'status': 'partial_failed_policy_or_callback',
                    'events_sha256': file_sha256(event_path) if event_path.exists() else None,
                    'raw_files_sha256': {str(p.relative_to(folder)): file_sha256(p)
                                        for p in sorted((folder / 'passes').rglob('*')) if p.is_file()}}
            row.update(status='oom' if run.get('failure_kind') == 'oom' else 'failed', failure_reason=run['error'],
                       runtime_s=None, epe_m=None, peak_allocated_bytes=None, peak_reserved_bytes=None,
                       n_scored_valid_observations=None, n_missing_predictions=None, n_nonfinite_predictions=None)
        else:
            _require(run.get('status') == 'completed', 'Run must be completed or explicitly failed')
            _require(run.get('fresh_tracker_session') is True and run.get('rng_reset_before_execution') is True,
                     'Measured execution requires fresh session and RNG reset')
            result_path, tracks_path = folder / 'chunk_result.json', folder / 'tracks.npz'
            result = ChunkResult.from_dict(_read(result_path)); result.costs.require_measured()
            _require(result.sequence_id == sequence_id and result.config_id == effective['policy_name']
                     and result.frame_ids == frames.tolist() and result.query_ids == ids.tolist()
                     and result.coordinate_frame == manifest.coordinate_frame and result.result_version == effective['policy_contract']['result_version']
                     and result.overlap == manifest.overlap, 'Scored result is not the complete frozen video/query cohort')
            signal = result.optional_signals['policy_execution']
            _require(signal['seed'] == run['seed'] and signal['mode'] == ('extend' if effective['decision_timing'] == 'inspect_and_retry' else 'direct')
                     and signal['policy_version'] == effective['policy_contract']['policy_version']
                     and signal['candidate_lengths'] == effective['policy_contract']['candidate_lengths']
                     and signal['verification_only'] is False, 'Result policy seed/version/menu differs from frozen run')
            costs = run['costs']
            _require(result.costs.runtime_s == costs['runtime_s'] and result.costs.n_passes == costs['n_passes']
                     and result.costs.peak_memory_mb * 2**20 == costs['peak_cuda_allocated_bytes']
                     and result.optional_signals['policy_execution']['runtime_scope'] == RUNTIME_SCOPE,
                     'Result and execution costs/timing differ')
            with np.load(tracks_path, allow_pickle=False) as tracks:
                for name, value in [('traj', result.trajectories_global), ('conf', result.confidence), ('query_uv', uv),
                                    ('query_ids', ids), ('frame_ids', frames), ('model_frame_ids', np.arange(len(frames)))]:
                    _same_array(tracks[name], value, name)
            receipt['attempt'] = _audit_journal(folder, run['passes'], run['decisions'], costs, uv, ids, frames, identity=run, result=result)
            _require(score_path is not None and score_path.is_file(), 'Completed attempt needs actual saved score artifact')
            summary = score_chunk_result(result, data['truth'])
            expected_score = {'sequence_id': sequence_id, 'config_id': result.config_id, 'split': 'val',
                              'example_origin': manifest.example_origin, 'measured_costs': True, 'score': summary.to_dict()}
            _require(_read(score_path) == expected_score, 'Saved score differs from recomputed actual tracks/ground truth')
            row['provenance'].update(score_path=str(score_path), score_sha256=file_sha256(score_path))
            row.update(status='completed', runtime_s=costs['runtime_s'], epe_m=summary.epe,
                       peak_allocated_bytes=costs['peak_cuda_allocated_bytes'], peak_reserved_bytes=costs['peak_cuda_reserved_bytes'],
                       n_scored_valid_observations=summary.n_valid, n_missing_predictions=summary.n_missing_pred,
                       n_nonfinite_predictions=int((data['valid'] & ~np.isfinite(result.trajectories_global).all(axis=-1)).sum()))
            receipt.update(result_sha256=file_sha256(result_path), tracks_sha256=file_sha256(tracks_path),
                           score_sha256=file_sha256(score_path), score_recomputed=True)
        records.append(row); receipts.append(receipt)
    cohort = [{'sequence_id': name, 'scene_family_id': data['manifest'].scene_family_id,
               **{key: data[key] for key in ('input_signature', 'evaluation_signature')}} for name, data in sorted(inputs.items())]
    canonical = {'schema_version': 1, 'kind': 'canonical_validation_records_v1',
                 'reference_config_id': plan['reference_config_id'], 'runner_source_sha256': shared_execution['runner_source_sha256'],
                 'repeat_seeds': protocol['repeat_seeds'], 'execution_provenance': shared_execution, 'hardware': shared_hardware,
                 'configs': [{'config_id': key, 'policy_name': value['effective_config']['policy_name'],
                              'config_sha256': value['config_sha256'], 'decision_timing': value['effective_config']['decision_timing']}
                             for key, value in configs.items()], 'cohort': cohort, 'records': records}
    selection = select_validation_policy(canonical)
    receipt = {'schema_version': 1, 'kind': 'validation_artifact_audit_v1', 'status': 'audited', 'validation_only': True,
               'source_artifacts_read': True, 'actual_scores_recomputed': True,
               'plan_sha256': file_sha256(plan_path), 'runs_index_sha256': file_sha256(index_path),
               'study_sha256': file_sha256(study_path), 'protocol_sha256': file_sha256(protocol_path),
               'global_split_isolation_verified': True, 'complete_measurement_grid_verified': True,
               'artifacts': receipts, 'selection_preview': selection}
    return canonical, receipt


def export_validation_artifacts(plan_path, runs_index_path, output):
    """Refuse overwrite and retain a failure receipt if any audit check fails."""
    output = Path(output); receipt_path = output.with_suffix(output.suffix + '.audit.json')
    _require(not output.exists() and not receipt_path.exists(), 'Refusing to overwrite validation records/audit receipt')
    # Reserve the audit receipt first; a failed audit never creates usable records.
    with receipt_path.open('x') as stream:
        stream.write('{}\n')
    try:
        canonical, receipt = audit_validation_artifacts(plan_path, runs_index_path)
        with output.open('x') as stream:
            stream.write(json.dumps(canonical, indent=2, allow_nan=False) + '\n')
        receipt['canonical_sha256'] = file_sha256(output)
        write_json(receipt_path, receipt)
        return receipt
    except Exception as error:
        write_json(receipt_path, {'schema_version': 1, 'kind': 'validation_artifact_audit_v1', 'status': 'failed',
                                 'validation_only': True, 'error_type': type(error).__name__, 'error': str(error)})
        raise
