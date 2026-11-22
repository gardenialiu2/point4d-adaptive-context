#!/usr/bin/env python3
"""Bounded real-model verification of fixed and scripted extension execution.

One model is loaded once. Legacy four-case verification remains the default.
Explicit version 0.2 verification adds 32-frame, shortening and seeded random
checks, including independently declared/replayed schedules and fresh reruns.
References are either live pinned-upstream runs or exactly matching saved runs.
This verifies execution; it does not tune confidence or load a learned policy.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adaptive_point4d.contracts import SequenceManifest, validate_manifest
from adaptive_point4d.paired_runner import validate_execution_inputs
from adaptive_point4d.runner import run_policy_session

CASES = ('fixed_48', 'fixed_64', 'verification_accept', 'verification_extend')
THREE_WAY_CASES = ('fixed_32', *CASES, 'verification_shorten',
                   'random_threeway_direct', 'random_threeway_extend')
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 1e-3
MAX_FRAMES = 120
MAX_QUERIES = 32


@dataclass
class VerificationInputs:
    images: np.ndarray
    query_uv: np.ndarray
    query_ids: np.ndarray
    frame_ids: np.ndarray
    manifest: SequenceManifest
    input_info: dict


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def snapshot_digest(snapshot: Any) -> str:
    """Fingerprint the full incoming numerical state, not just final tracks."""
    digest = hashlib.sha256()
    metadata = {name: getattr(snapshot, name, None) for name in
                ('state_id', 'start_frame', 'end_frame', 'frame_count', 'overlap', 'committed_until')}
    metadata['passes'] = [{name: getattr(chunk, name, None) for name in
                          ('start', 'end', 'length', 'requested_length', 'terminal', 'input_state_id')}
                         for chunk in snapshot.passes]
    if hasattr(snapshot, 'appearance'):
        metadata['appearance_dtype'] = snapshot.appearance.dtype
    # Mutable profiling/timing values intentionally do not define tracker state.
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    arrays = [snapshot.traj, snapshot.conf]
    for name in ('overlap_geometry',):
        if hasattr(snapshot, name):
            arrays.append(getattr(snapshot, name))
    if hasattr(snapshot, 'appearance'):
        arrays.append(snapshot.appearance.values)
    if hasattr(snapshot, 'transform'):
        for part in snapshot.transform:
            arrays.append(np.asarray(part))
    for chunk in snapshot.passes:
        arrays.extend((chunk.traj_global, chunk.pred_local, chunk.confidence))
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class AuditedSession:
    def __init__(self, session):
        self.session = session
        self.audits = []

    def __getattr__(self, name):
        return getattr(self.session, name)

    def initial(self, length=48):
        return self.session.initial(length)

    def advance(self, incoming, length):
        before = snapshot_digest(incoming)
        try:
            result = self.session.advance(incoming, length)
        finally:
            after = snapshot_digest(incoming)
            audit = {'input_state_id': incoming.state_id, 'requested_length': length,
                     'before_sha256': before, 'after_sha256': after, 'unchanged': before == after}
            self.audits.append(audit)
            if before != after:
                raise RuntimeError('A policy pass mutated its incoming tracker snapshot')
        return result


def compare_arrays(actual, expected, *, label: str, atol: float, rtol: float) -> dict:
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f'{label}: shape mismatch {actual.shape} != {expected.shape}')
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise AssertionError(f'{label}: nonfinite output; equivalence not established')
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    allowed = atol + rtol * np.abs(expected.astype(np.float64))
    mismatches = difference > allowed
    summary = {'label': label, 'shape': list(actual.shape), 'atol': atol, 'rtol': rtol,
               'max_abs_error': float(difference.max(initial=0)),
               'mismatch_values': int(mismatches.sum()), 'passed': not bool(mismatches.any())}
    if mismatches.any():
        raise AssertionError(f'{label}: {summary["mismatch_values"]} values exceed predeclared '
                             f'atol={atol}, rtol={rtol}; max_abs_error={summary["max_abs_error"]}')
    return summary


def load_saved_reference(path: Path, inputs: VerificationInputs, hardware: dict,
                         length: int, seed: int, *, allow_three_way: bool = False):
    """Reject cached reference reuse unless identity/provenance matches exactly."""
    if length not in (48, 64) and not (
            length == 32 and allow_three_way and inputs.manifest.manifest_version == '0.2'
            and list(inputs.manifest.lengths) == [32, 48, 64]):
        raise ValueError('32-frame references require explicit three-way verification and a v0.2 manifest')
    record = json.loads((path / 'run.json').read_text())
    tracker_reference = record.get('execution_kind') == 'real_cuda_correctness'
    if tracker_reference:
        if record.get('status') != 'passed':
            raise ValueError('Saved tracker verification must have passed all its gates')
        reference_check = next((x for x in record.get('checks', [])
                                if x.get('name') == f'upstream_vs_stateful_fixed_{length}'), None)
        if reference_check is None or reference_check.get('status') != 'passed':
            raise ValueError('Saved tracker reference gate is absent or failed')
        artifact = record.get('artifacts', {}).get(f'fixed_reference_{length}')
        if not artifact:
            raise ValueError('Saved tracker reference artifact is absent')
        if artifact.get('file') != f'fixed_reference_{length}.npz':
            raise ValueError('Saved tracker reference artifact filename differs from its declared length')
        if length == 32 and 32 not in record.get('lengths', []):
            raise ValueError('Saved tracker verification did not explicitly declare length 32')
        tracks_path = path / artifact['file']
        if hashlib.sha256(tracks_path.read_bytes()).hexdigest() != artifact.get('sha256'):
            raise ValueError('Saved tracker reference artifact checksum differs')
        recorded_input = record
        frame_key = 'source_frame_ids'
        previous_costs = reference_check.get('reference_costs')
    else:
        if (record.get('status') != 'completed' or record.get('dry_run') is True
                or record.get('chunk_size') != length
                or record.get('overlap') != 8):
            raise ValueError('Saved reference must be a completed matching fixed-length baseline')
        tracks_path = path / 'tracks.npz'
        recorded_input = record.get('input', {})
        frame_key = 'frame_ids'
        previous_costs = record.get('costs')
    if record.get('seed') != seed:
        raise ValueError('Saved reference seed differs')
    for key in ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256'):
        current, recorded = inputs.input_info.get(key), recorded_input.get(key)
        if not current or current != recorded:
            raise ValueError(f'Saved reference input hash differs: {key}')
    for key in ('checkpoint_sha256', 'upstream_commit', 'torch_version', 'cuda_version', 'precision'):
        if not hardware.get(key) or record.get('hardware', {}).get(key) != hardware[key]:
            raise ValueError(f'Saved reference hardware/provenance differs: {key}')
    with np.load(tracks_path, allow_pickle=False) as saved:
        for name, expected in [(frame_key, inputs.frame_ids), ('query_ids', inputs.query_ids),
                               ('query_uv', inputs.query_uv)]:
            if not np.array_equal(saved[name], expected):
                raise ValueError(f'Saved reference identity differs: {name}')
        traj, conf = np.array(saved['traj'], copy=True), np.array(saved['conf'], copy=True)
    if (traj.shape != (len(inputs.images), len(inputs.query_ids), 3)
            or conf.shape != (len(inputs.images), len(inputs.query_ids))
            or not np.isfinite(traj).all() or not np.isfinite(conf).all()):
        raise ValueError('Saved reference contains nonfinite predictions or an incomplete array layout')
    return traj, conf, {'source': 'saved_reference', 'path': str(path.resolve()),
                        'format': 'tracker_verification' if tracker_reference else 'baseline',
                        'previous_run_costs': previous_costs, 'current_execution_passes': 0}


def verify_extension_ledger(outcome) -> dict:
    ledger = outcome.passes
    rejected = [entry for entry in ledger if not entry['accepted']]
    noninitial = 0
    for position, entry in enumerate(ledger):
        if entry['stage'] == 'extension':
            if position == 0:
                raise AssertionError('Extension has no preceding standard pass')
            standard = ledger[position - 1]
            if (standard['stage'] != 'standard' or standard['requested_length'] != 48
                    or standard['accepted'] or entry['requested_length'] != 64 or not entry['accepted']
                    or standard['input_state_id'] != entry['input_state_id']):
                raise AssertionError('Rejected 48 and accepted 64 must share the exact incoming state')
            noninitial += int(position > 1)
    extension_count = sum(x['stage'] == 'extension' for x in ledger)
    if extension_count < 2 or noninitial < 1 or len(rejected) != extension_count:
        raise AssertionError('Bounded verification must exercise both initial and noninitial 48-to-64 retries')
    if outcome.costs['n_passes'] != len(ledger) or outcome.costs['n_rejected_passes'] != len(rejected):
        raise AssertionError('Policy cost ledger omitted attempted/rejected passes')
    expected_encoded = sum(entry['window']['length'] for entry in ledger)
    if outcome.costs['encoded_frames_all_passes'] != expected_encoded:
        raise AssertionError('Encoded-frame ledger omitted a rejected pass')
    pass_seconds = sum(entry['costs']['runtime_s'] for entry in ledger)
    if not np.isclose(outcome.costs['inference_pass_seconds'], pass_seconds, rtol=1e-12, atol=1e-12):
        raise AssertionError('Inference runtime ledger omitted attempted pass cost')
    return {'passed': True, 'attempted_passes': len(ledger), 'rejected_passes': len(rejected),
            'extension_count': extension_count, 'noninitial_extension_count': noninitial,
            'encoded_frames_all_passes': expected_encoded, 'inference_pass_seconds': pass_seconds}


def declare_schedule(policy_name: str, frame_count: int, seed: int) -> list[dict]:
    """Independent seed/action/window oracle, declared before policy execution.

    It calls neither runner.decide nor run_policy_session and sees no model
    outputs, annotations or recorded policy decisions. Replaying its accepted
    actions from predicted states therefore audits policy dispatch and rejection
    isolation independently of the policy runner's control flow.
    """
    plan, previous_end, observed = [], None, -1
    while previous_end is None or previous_end < frame_count - 1:
        start = 0 if previous_end is None else previous_end - 7
        remaining, step = frame_count - start, len(plan)
        step_seed = int(np.random.SeedSequence([seed, step]).generate_state(1)[0])
        rng = np.random.default_rng(step_seed)
        mode = 'direct'
        if policy_name.startswith('fixed_'):
            action = requested = int(policy_name.split('_')[-1])
        elif policy_name == 'random_threeway_direct':
            action = requested = int(rng.choice([32, 48, 64]))
        else:
            mode = 'extend'
            if policy_name == 'verification_accept':
                action = 'accept'
            elif policy_name == 'verification_extend':
                action = 'accept' if remaining <= 48 else 'extend'
            elif policy_name == 'verification_shorten':
                action = 'accept' if remaining <= 32 else 'shorten'
            elif policy_name == 'random_threeway_extend':
                action = 'accept' if remaining <= 32 else str(rng.choice(['shorten', 'accept', 'extend']))
            else:
                raise ValueError(f'No independent verification schedule for {policy_name}')
            requested = {'shorten': 32, 'accept': 48, 'extend': 64}[action]
        end = min(start + requested, frame_count) - 1
        observed = max(observed, end, min(start + 48, frame_count) - 1 if mode == 'extend' else end)
        plan.append({'decision_index': step, 'mode': mode, 'action': action,
                     'requested_length': requested, 'model_start': start, 'model_end': end,
                     'length': end - start + 1, 'terminal': end - start + 1 < requested,
                     'attempted_passes': 2 if mode == 'extend' and action != 'accept' else 1,
                     'furthest_observed_model_frame': observed})
        previous_end = end
    return plan


def _window_trace(outcome) -> list[tuple]:
    return [(p.start, p.end, p.length) for p in outcome.snapshot.passes]


def verify_policy_ledger(outcome, inputs: VerificationInputs, plan: list[dict]) -> dict:
    """Check full coverage, predicted-state dispatch, every retry and its cost."""
    ledger, decisions = outcome.passes, outcome.decisions
    if len(decisions) != len(plan) or not ledger:
        raise AssertionError('Policy decision count differs from the independently declared schedule')
    consumed, current_state, expected_start = [], ledger[0]['input_state_id'], 0
    retry_counts = {32: 0, 64: 0}
    noninitial_retries = {32: 0, 64: 0}
    observed = -1
    for index, (detail, wanted) in enumerate(zip(decisions, plan)):
        choice = detail['decision']
        if (choice['action'] != wanted['action'] or choice['mode'] != wanted['mode']
                or detail['input_state_id'] != current_state or choice['state_id'] != current_state):
            raise AssertionError('Policy action/input state differs from the independent seeded schedule')
        if detail.get('features') is not None:
            raise AssertionError('Fixed/scripted/random verification must not consume confidence or annotation features')
        selected = detail['accepted_pass_index']
        standard = detail['standard_pass_index']
        positions = [selected] if standard is None or selected == standard else [standard, selected]
        if positions != list(range(len(consumed), len(consumed) + wanted['attempted_passes'])):
            raise AssertionError('Policy ledger omitted/reordered an attempted or rejected pass')
        if any(type(position) is not int or not 0 <= position < len(ledger) for position in positions):
            raise AssertionError('Invalid policy pass index')
        for position in positions:
            entry = ledger[position]
            window = entry['window']
            requested = wanted['requested_length'] if position == selected else 48
            span = min(requested, len(inputs.frame_ids) - expected_start)
            end = expected_start + span - 1
            stage = ('direct' if wanted['mode'] == 'direct' else
                     'standard' if position == standard else
                     'shortening' if requested == 32 else 'extension')
            if (entry['pass_index'] != position or entry['input_state_id'] != current_state
                    or entry['requested_length'] != requested or entry['stage'] != stage
                    or bool(entry['accepted']) != (position == selected)
                    or (window['model_start'], window['model_end'], window['length'], window['terminal'])
                    != (expected_start, end, span, span < requested)
                    or (window['source_start'], window['source_end'])
                    != (int(inputs.frame_ids[expected_start]), int(inputs.frame_ids[end]))):
                raise AssertionError('Policy pass window/stage/acceptance differs from independent state replay')
            observed = max(observed, end)
            if (entry.get('furthest_observed_model_frame') != observed
                    or entry.get('furthest_observed_source_frame') != int(inputs.frame_ids[observed])):
                raise AssertionError('Policy observation frontier omitted an inferred peek/retry')
        chosen = ledger[selected]
        if standard is not None and selected != standard:
            retry_counts[wanted['requested_length']] += 1
            noninitial_retries[wanted['requested_length']] += int(index > 0)
        if (detail['accepted_model_endpoint'] != wanted['model_end']
                or detail['accepted_source_endpoint'] != int(inputs.frame_ids[wanted['model_end']])
                or detail['furthest_observed_model_frame'] != observed
                or detail['observed_beyond_accepted_frames'] != max(0, observed - wanted['model_end'])):
            raise AssertionError('Policy committed endpoint/frontier differs from independently selected action')
        consumed.extend(positions)
        current_state, expected_start = chosen['output_state_id'], wanted['model_end'] - 7
    if len(consumed) != len(ledger):
        raise AssertionError('Policy pass ledger contains unaccounted attempts')
    expected_windows = [(x['model_start'], x['model_end'], x['length']) for x in plan]
    if _window_trace(outcome) != expected_windows or outcome.snapshot.end_frame != len(inputs.frame_ids) - 1:
        raise AssertionError('Accepted policy snapshots do not cover the full declared video')
    rejected = sum(not entry['accepted'] for entry in ledger)
    encoded = sum(entry['window']['length'] for entry in ledger)
    runtimes = [entry['costs'].get('runtime_s') for entry in ledger]
    if (any(value is None or not np.isfinite(value) or value < 0 for value in runtimes)
            or any(entry['costs'].get('n_passes', 1) != 1 for entry in ledger)
            or outcome.costs['n_passes'] != len(ledger)
            or outcome.costs['n_accepted_passes'] != len(plan)
            or outcome.costs['n_rejected_passes'] != rejected
            or outcome.costs['encoded_frames_all_passes'] != encoded
            or not np.isclose(outcome.costs['inference_pass_seconds'], sum(runtimes), rtol=1e-12, atol=1e-12)):
        raise AssertionError('Policy cost ledger omitted attempted/rejected pass work')
    return {'passed': True, 'attempted_passes': len(ledger), 'accepted_passes': len(plan),
            'rejected_passes': rejected, 'encoded_frames_all_passes': encoded,
            'inference_pass_seconds': sum(runtimes), 'retry_counts': {str(k): v for k, v in retry_counts.items()},
            'noninitial_retry_counts': {str(k): v for k, v in noninitial_retries.items()},
            'no_features_or_ground_truth_used': True}


def replay_declared_schedule(session, inputs, plan, *, on_pass, on_event):
    """Replay accepted lengths only from predicted states, bypassing policy code.

    No 48-frame peek is needed by this independent reference: the random actions
    were already declared from the seed. The primary policy must still charge
    all its peeks. These extra verification passes are recorded separately.
    """
    from types import SimpleNamespace
    from adaptive_point4d.paired_runner import aggregate_pass_costs
    from adaptive_point4d.triple_runner import snapshot_to_three_way_result

    snapshot, ledger = None, []
    started = time.perf_counter()
    for number, wanted in enumerate(plan):
        incoming_id = 'independent-replay-initial' if snapshot is None else snapshot.state_id
        on_event({'event': 'pass_started', 'pass_index': number, 'stage': 'independent_schedule_replay',
                  'requested_length': wanted['requested_length'], 'input_state_id': incoming_id})
        began = time.perf_counter()
        try:
            snapshot = (session.initial(wanted['requested_length']) if snapshot is None else
                        session.advance(snapshot, wanted['requested_length']))
        except Exception as error:
            on_event({'event': 'pass_failed', 'pass_index': number,
                      'stage': 'independent_schedule_replay', 'wall_seconds': time.perf_counter() - began,
                      'error_type': type(error).__name__, 'error': str(error)})
            raise
        chunk = snapshot.passes[-1]
        if (chunk.start, chunk.end, chunk.length) != (wanted['model_start'], wanted['model_end'], wanted['length']):
            raise AssertionError('Independent replay tracker returned a different requested window')
        entry = {'pass_index': number, 'stage': 'independent_schedule_replay', 'accepted': True,
                 'input_state_id': incoming_id, 'output_state_id': snapshot.state_id,
                 'requested_length': wanted['requested_length'], 'costs': dict(chunk.costs),
                 'window': {'model_start': chunk.start, 'model_end': chunk.end,
                            'source_start': int(inputs.frame_ids[chunk.start]),
                            'source_end': int(inputs.frame_ids[chunk.end]),
                            'length': chunk.length, 'terminal': chunk.terminal}}
        ledger.append(entry)
        on_pass(number, chunk, entry)
        on_event({'event': 'pass_completed', **entry})
    if snapshot is None or snapshot.end_frame != len(inputs.frame_ids) - 1:
        raise AssertionError('Independent schedule replay did not reach the common endpoint')
    result = snapshot_to_three_way_result(snapshot, inputs.manifest, inputs.frame_ids,
        config_id='independent_seeded_schedule_replay', input_state_id='independent-replay-initial')
    total = aggregate_pass_costs(snapshot.passes)
    return SimpleNamespace(snapshot=snapshot, result=result, passes=ledger, decisions=[],
        costs={'runtime_s': time.perf_counter() - started, 'inference_pass_seconds': total.runtime_s,
               'n_passes': total.n_passes, 'n_accepted_passes': len(ledger), 'n_rejected_passes': 0,
               'encoded_frames_all_passes': sum(p.length for p in snapshot.passes), 'measured': total.measured,
               'scope': 'Additional accepted-path reference execution; excludes primary policy peeks'})


def verify_policy_run(output: Path, *, input_loader: Callable, model_loader: Callable,
                      reference_runner: Callable, session_factory: Callable,
                      seed: int = 0, atol: float = DEFAULT_ATOL, rtol: float = DEFAULT_RTOL,
                      saved_references: dict[int, Path] | None = None,
                      reset_rng: Callable | None = None, require_real: bool = True,
                      lengths=(48, 64)) -> dict:
    """Legacy four-case API by default; explicit v0.2 opts into the full gate."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    record = {'schema_version': 1, 'status': 'started', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'purpose': 'execution verification only; not held-out policy accuracy or scheduler learning',
              'cases': list(CASES), 'case_records': {}, 'references': {}, 'checks': [],
              'seed': seed, 'tolerance': {'trajectory_atol': atol if np.isfinite(atol) else None,
                                       'confidence_atol': atol if np.isfinite(atol) else None,
                                       'rtol': rtol if np.isfinite(rtol) else None,
                                       'frozen_before_execution': True, 'automatic_relaxation': False},
              'bounds': {'required_frames': 120, 'max_frames': MAX_FRAMES, 'max_queries': MAX_QUERIES},
              'require_real_backend': require_real, 'annotations_loaded': False,
              'rng_reset_before_each_trial': reset_rng is not None,
              'bitwise_gpu_determinism_assumed': False,
              'model_load_count': 0, 'execution_order': []}
    manifest_path = output / 'run.json'
    write_json(manifest_path, record)
    began = time.perf_counter()
    current_case = None
    try:
        lengths = tuple(lengths)
        if (any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in lengths)
                or lengths not in ((48, 64), (32, 48, 64))):
            raise ValueError('Declare legacy lengths 48 64 or explicit three-way lengths 32 48 64')
        expanded = lengths == (32, 48, 64)
        if saved_references and set(saved_references) - set(lengths):
            raise ValueError('Saved reference lengths require the matching explicit verification menu')
        primary_cases = THREE_WAY_CASES if expanded else CASES
        trials = []
        for policy in primary_cases:
            trials.append((policy, policy, 'policy'))
            if policy.startswith('random_threeway_'):
                trials.extend([(policy + '_schedule_replay', policy, 'independent_schedule_replay'),
                               (policy + '_repeat', policy, 'deterministic_rerun')])
        record.update(schema_version=2 if expanded else 1, lengths=list(lengths),
                      primary_cases=list(primary_cases), cases=[x[0] for x in trials])
        if seed < 0 or not (np.isfinite(atol) and np.isfinite(rtol)) or min(atol, rtol) < 0:
            raise ValueError('Seed/tolerances must be finite and nonnegative')
        inputs = input_loader()
        validate_manifest(inputs.manifest)
        validate_execution_inputs(inputs.images, inputs.query_uv, inputs.query_ids, inputs.frame_ids, inputs.manifest)
        if expanded and (inputs.manifest.manifest_version != '0.2' or inputs.manifest.lengths != [32, 48, 64]):
            raise ValueError('Expanded policy verification requires an explicit v0.2 [32,48,64] manifest')
        if len(inputs.images) != 120 or len(inputs.query_uv) > MAX_QUERIES:
            raise ValueError('Policy verification requires exactly 120 frames and at most 32 queries')
        plans = {name: declare_schedule(name, 120, seed) for name in primary_cases}
        record.update(input=inputs.input_info, frame_ids=inputs.frame_ids.tolist(),
                      query_ids=inputs.query_ids.tolist(), sequence_manifest=inputs.manifest.to_dict(),
                      declared_schedules=plans, schedule_oracle='independent seed/action/window code; declared before inference')
        try:
            record['runner_commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
            record['runner_dirty'] = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
        except subprocess.CalledProcessError:
            record['runner_commit'] = None
        write_json(manifest_path, record)
        loaded = time.perf_counter()
        model, hardware = model_loader()
        record.update(model_load_count=1, model_loading_seconds=time.perf_counter() - loaded, hardware=hardware)
        write_json(manifest_path, record)
        rng = reset_rng or (lambda value: np.random.seed(value))
        references = {}
        for length in lengths:
            rng(seed)
            if saved_references and length in saved_references:
                traj, conf, costs = load_saved_reference(saved_references[length], inputs, hardware, length, seed,
                                                        allow_three_way=expanded)
            else:
                traj, conf, costs = reference_runner(model, inputs, length)
                costs = {'source': 'live_pinned_upstream', 'costs': costs}
            compare_arrays(traj, traj, label=f'reference_{length}_finite', atol=atol, rtol=rtol)
            compare_arrays(conf, conf, label=f'reference_{length}_confidence_finite', atol=atol, rtol=rtol)
            if traj.shape != (120, len(inputs.query_ids), 3) or conf.shape != (120, len(inputs.query_ids)):
                raise AssertionError('Reference shape differs from exact verification inputs')
            ref_dir = output / f'upstream_fixed_{length}'
            ref_dir.mkdir()
            np.savez_compressed(ref_dir / 'tracks.npz', traj=traj, conf=conf,
                                frame_ids=inputs.frame_ids, query_ids=inputs.query_ids, query_uv=inputs.query_uv)
            write_json(ref_dir / 'reference.json', costs)
            references[length] = (traj, conf)
            record['references'][str(length)] = costs
            record['execution_order'].append(f'upstream_fixed_{length}')
            write_json(manifest_path, record)
        outcomes = {}
        for name, policy, kind in trials:
            current_case = name
            rng(seed)
            case_dir = output / name
            case_dir.mkdir()
            raw_dir = case_dir / 'passes'
            raw_dir.mkdir()
            case_record = {'status': 'started', 'policy': policy, 'trial_kind': kind,
                           'declared_schedule': plans[policy],
                           'started_utc': datetime.now(timezone.utc).isoformat()}
            write_json(case_dir / 'run.json', case_record)
            audit = AuditedSession(session_factory(model, inputs))

            def save_pass(number, chunk, entry):
                with (raw_dir / f'pass-{number:04d}.npz').open('xb') as stream:
                    np.savez_compressed(stream, traj_global=chunk.traj_global, pred_local=chunk.pred_local,
                                        conf=chunk.confidence, frame_ids=inputs.frame_ids[chunk.start:chunk.end + 1],
                                        model_frame_ids=np.arange(chunk.start, chunk.end + 1), query_ids=inputs.query_ids)
                write_json(raw_dir / f'pass-{number:04d}.json', entry)

            def save_event(event):
                with (case_dir / 'events.jsonl').open('a') as stream:
                    stream.write(json.dumps(event, allow_nan=False) + '\n')
                    stream.flush()

            try:
                if kind == 'independent_schedule_replay':
                    outcome = replay_declared_schedule(audit, inputs, plans[policy],
                                                       on_pass=save_pass, on_event=save_event)
                else:
                    outcome = run_policy_session(audit, inputs.manifest, inputs.frame_ids, policy, seed=seed,
                                                 on_event=save_event, on_pass=save_pass)
                if require_real:
                    outcome.result.costs.require_measured()
                for entry in outcome.passes:
                    write_json(raw_dir / f'pass-{entry["pass_index"]:04d}.json', entry)
                np.savez_compressed(case_dir / 'tracks.npz', traj=outcome.snapshot.traj, conf=outcome.snapshot.conf,
                                    frame_ids=inputs.frame_ids, query_ids=inputs.query_ids, query_uv=inputs.query_uv)
                write_json(case_dir / 'chunk_result.json', outcome.result.to_dict())
                case_record.update(status='completed', costs=outcome.costs, passes=outcome.passes,
                                   decisions=outcome.decisions, snapshot_audits=audit.audits,
                                   selected_windows=[w.to_dict() for w in outcome.result.windows])
                if not audit.audits or not all(x['unchanged'] for x in audit.audits):
                    raise AssertionError('Incoming snapshots were not independently checked')
                if kind != 'independent_schedule_replay':
                    case_record['ledger_audit'] = verify_policy_ledger(outcome, inputs, plans[policy])
                expected_windows = [(x['model_start'], x['model_end'], x['length']) for x in plans[policy]]
                if _window_trace(outcome) != expected_windows:
                    raise AssertionError('Accepted windows differ from independently declared schedule')
                if (outcome.snapshot.traj.shape != (120, len(inputs.query_ids), 3)
                        or outcome.snapshot.conf.shape != (120, len(inputs.query_ids))
                        or not np.isfinite(outcome.snapshot.traj).all()
                        or not np.isfinite(outcome.snapshot.conf).all()):
                    raise AssertionError('Policy/replay returned nonfinite or incomplete outputs')

                actual_snapshot = outcome.snapshot
                expected_arrays = None
                if kind == 'independent_schedule_replay':
                    actual_snapshot = outcomes[policy].snapshot
                    expected_arrays = (outcome.snapshot.traj, outcome.snapshot.conf)
                    comparison_label = f'{policy}_vs_independent_schedule'
                elif kind == 'deterministic_rerun':
                    original = outcomes[policy]
                    if ([x['decision']['action'] for x in outcome.decisions]
                            != [x['decision']['action'] for x in original.decisions]):
                        raise AssertionError('Seeded policy decisions changed on a fresh rerun')
                    expected_arrays = (original.snapshot.traj, original.snapshot.conf)
                    comparison_label = f'{policy}_deterministic_rerun'
                elif policy.startswith('fixed_'):
                    expected_arrays = references[int(policy.split('_')[-1])]
                    comparison_label = f'{name}_vs_upstream'
                elif policy.startswith('verification_'):
                    fixed_name = {'verification_accept': 'fixed_48', 'verification_extend': 'fixed_64',
                                  'verification_shorten': 'fixed_32'}[policy]
                    expected_arrays = (outcomes[fixed_name].snapshot.traj, outcomes[fixed_name].snapshot.conf)
                    comparison_label = f'{name}_vs_{fixed_name}'
                if expected_arrays is not None:
                    for array_name, actual, expected in [('traj', actual_snapshot.traj, expected_arrays[0]),
                                                         ('conf', actual_snapshot.conf, expected_arrays[1])]:
                        check = compare_arrays(actual, expected, label=f'{comparison_label}_{array_name}',
                                               atol=atol, rtol=rtol)
                        record['checks'].append(check)
                        write_json(manifest_path, record)
                if policy == 'verification_accept' and outcome.costs['n_rejected_passes'] != 0:
                    raise AssertionError('Always-accept unexpectedly rejected a pass')
                if policy == 'verification_extend':
                    record['checks'].append({'label': 'extension_ledger', **verify_extension_ledger(outcome)})
                if policy == 'verification_shorten':
                    audit_result = case_record['ledger_audit']
                    if (audit_result['retry_counts']['32'] < 2
                            or audit_result['noninitial_retry_counts']['32'] < 1):
                        raise AssertionError('Shortening must exercise initial and noninitial same-state retries')
                    record['checks'].append({'label': 'shortening_ledger', **audit_result})
                outcomes[name] = outcome
            except Exception as error:
                case_record.update(status='failed', error_type=type(error).__name__, error=str(error),
                                   snapshot_audits=audit.audits, partial_costs=dict(getattr(error, 'partial_costs', {})))
                write_json(case_dir / 'run.json', case_record)
                raise
            write_json(case_dir / 'run.json', case_record)
            record['case_records'][name] = case_record
            record['execution_order'].append(name)
            write_json(manifest_path, record)

        record.update(status='verified', finished_utc=datetime.now(timezone.utc).isoformat(),
                      verification_wall_seconds=time.perf_counter() - began,
                      real_gpu_verification=bool(require_real), current_case=None)
        write_json(manifest_path, record)
        return record
    except Exception as error:
        record.update(status='failed', error_type=type(error).__name__, error=str(error),
                      current_case=current_case, verification_wall_seconds=time.perf_counter() - began,
                      partial_costs=dict(getattr(error, 'partial_costs', {})))
        write_json(manifest_path, record)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='Exactly 120-frame Part A input manifest')
    parser.add_argument('--sequence-manifest', type=Path, required=True, help='Matching Part B source-frame/query contract')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-48', type=Path, help='Optional exact-input saved fixed-48 baseline directory')
    parser.add_argument('--reference-64', type=Path, help='Optional exact-input saved fixed-64 baseline directory')
    parser.add_argument('--reference-32', type=Path, help='Saved fixed-32 reference; requires explicit three-way verification')
    parser.add_argument('--lengths', type=int, nargs='+', choices=(32, 48, 64), default=[48, 64],
                        help='Default 48 64 retains the four legacy cases; 32 48 64 opts into the full v0.2 gate')
    parser.add_argument('--upstream-root', type=Path, default=ROOT / 'third_party/Point4D')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/point4d_final.pt')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--atol', type=float, default=DEFAULT_ATOL)
    parser.add_argument('--rtol', type=float, default=DEFAULT_RTOL)
    args = parser.parse_args(argv)

    def inputs():
        from adaptive_point4d.inputs import load_inputs
        images, uv, query_ids, frames, info = load_inputs(args.manifest)
        manifest = SequenceManifest.from_dict(json.loads(args.sequence_manifest.read_text()))
        return VerificationInputs(images, uv, query_ids, frames, manifest, info)

    def model_loader():
        from adaptive_point4d.backbone import load_frozen
        seed_rng(args.seed)
        return load_frozen(args.upstream_root, args.checkpoint, json.loads((ROOT / 'configs/upstream.json').read_text()))

    def reference(model, data, length):
        from adaptive_point4d.backbone import run_fixed
        return run_fixed(model, data.images, data.query_uv, length, 8)

    def session(model, data):
        from adaptive_point4d.handoff import TrackerSession
        return TrackerSession(model, data.images, data.query_uv, overlap=8)

    def seed_rng(value):
        import torch
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)
        torch.cuda.manual_seed_all(value)

    saved = {length: path for length, path in [(32, args.reference_32), (48, args.reference_48), (64, args.reference_64)] if path}
    result = verify_policy_run(args.output, input_loader=inputs, model_loader=model_loader,
                               reference_runner=reference, session_factory=session, seed=args.seed,
                               atol=args.atol, rtol=args.rtol, saved_references=saved,
                               reset_rng=seed_rng, require_real=True, lengths=args.lengths)
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']),
                      'model_load_count': result['model_load_count'], 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
