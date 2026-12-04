"""Execute Part B policies without exposing annotations or hiding rejected passes.

The session is the immutable ``handoff.TrackerSession`` interface. A policy sees
only the latest already inferred chunk. Every attempted pass has its own ledger
entry; selecting a 64-frame retry never erases the 48-frame pass that requested it.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from adaptive_point4d.contracts import (
    SIX_WAY_LENGTHS, ChunkResult, ChunkWindow, CostRecord, PolicyDecision, SequenceManifest,
    validate_chunk_result, validate_decision, validate_manifest,
)
from adaptive_point4d.features import extract_confidence_features
from adaptive_point4d.policies import POLICY_NAMES, decide, load_policy_config

# Scripted integration checks, not tuned/confidence policies or learned models.
VERIFICATION_POLICIES = ('verification_accept', 'verification_extend', 'verification_shorten')
THREE_WAY_POLICY_NAMES = ('fixed_32', 'random_threeway_direct', 'random_threeway_extend',
                          'verification_shorten')
EXECUTION_POLICY_NAMES = POLICY_NAMES + VERIFICATION_POLICIES + (
    'fixed_32', 'random_threeway_direct', 'random_threeway_extend')
# December 1 diagnostics on the six-length menu. They read no confidence and no
# ground truth. Settings come from the config file, so every run is reproducible.
#   diag_fixed          {"length": L}                      L on every chunk, first included
#   diag_random         {"seed": s, "first_length": 48}    first chunk 48, then uniform over the menu
#   diag_forced_switch  {"switch_length": L, "switch_decision": k, "base_length": 48}
#                       base length everywhere except decision k (k >= 1)
DIAGNOSTIC_POLICY_NAMES = ('diag_fixed', 'diag_random', 'diag_forced_switch')


def _diagnostic_settings(policy_name: str, config: dict) -> dict:
    def length(value: Any, field: str) -> int:
        number = int(value)
        if number not in SIX_WAY_LENGTHS:
            raise ValueError(f'{policy_name} {field} must be one of {list(SIX_WAY_LENGTHS)}')
        return number

    if policy_name == 'diag_fixed':
        return {'length': length(config['length'], 'length')}
    if policy_name == 'diag_random':
        seed = int(config['seed'])
        if seed < 0:
            raise ValueError('diag_random seed must be nonnegative')
        menu = [length(item, 'lengths') for item in config.get('lengths', SIX_WAY_LENGTHS)]
        if not menu:
            raise ValueError('diag_random needs at least one length')
        return {'seed': seed, 'lengths': menu,
                'first_length': length(config.get('first_length', 48), 'first_length')}
    if policy_name == 'diag_forced_switch':
        decision = int(config['switch_decision'])
        if decision < 1:
            raise ValueError('diag_forced_switch switch_decision must be at least 1; decision 0 is the first chunk')
        return {'base_length': length(config.get('base_length', 48), 'base_length'),
                'switch_length': length(config['switch_length'], 'switch_length'),
                'switch_decision': decision}
    raise ValueError(f'{policy_name} is not a diagnostic policy')


def _diagnostic_decision(policy_name: str, settings: dict, step: int) -> dict:
    seed = None
    if policy_name == 'diag_fixed':
        action, reason = settings['length'], 'diagnostic_fixed_length'
    elif policy_name == 'diag_random':
        seed = settings['seed']
        if step == 0:
            action, reason = settings['first_length'], 'diagnostic_random_first_chunk_fixed'
        else:
            generator = np.random.default_rng(np.random.SeedSequence([seed, step]))
            action, reason = int(generator.choice(settings['lengths'])), 'diagnostic_random_uniform'
    else:
        forced = step == settings['switch_decision']
        action = settings['switch_length'] if forced else settings['base_length']
        reason = 'diagnostic_forced_switch' if forced else 'diagnostic_base_length'
    return {'mode': 'direct', 'action': int(action), 'availability': 'previous_accepted',
            'reason': reason, 'seed': seed}


def _public_chunk(chunk: dict) -> dict:
    """A history entry without the raw trajectory tail, for decision logs."""
    return {key: value for key, value in chunk.items() if key not in ('traj_tail', 'frame_tail')}


def policy_contract(policy_name: str, manifest: SequenceManifest) -> dict:
    """Keep legacy selectors two-way; new menus require an explicit clip version."""
    if policy_name == 'learned_direct' or policy_name in DIAGNOSTIC_POLICY_NAMES:
        if (manifest.manifest_version != '0.3'
                or list(manifest.lengths) != list(SIX_WAY_LENGTHS)):
            raise ValueError(f'{policy_name} requires manifest_version=0.3 and '
                             'lengths=[32, 48, 64, 80, 96, 128]')
        return {'policy_version': '0.3', 'result_version': '0.3',
                'candidate_lengths': list(SIX_WAY_LENGTHS), 'three_way': False}
    if policy_name not in EXECUTION_POLICY_NAMES:
        if 'learned' in policy_name or ('threeway' in policy_name and 'confidence' in policy_name):
            raise ValueError('Requested frozen policy is unavailable: Part B must supply its '
                             'inference loader, feature contract, and frozen configuration; '
                             'no three-way confidence thresholds or learned loader are inferred')
        raise ValueError(f'Unknown policy {policy_name}')
    three_way = policy_name in THREE_WAY_POLICY_NAMES
    if three_way and (manifest.manifest_version != '0.2' or list(manifest.lengths) != [32, 48, 64]):
        raise ValueError('Three-way policy execution requires manifest_version=0.2 and lengths=[32,48,64]')
    return {'policy_version': '0.2' if three_way else '0.1',
            'result_version': manifest.manifest_version,
            'candidate_lengths': [32, 48, 64] if three_way else [48, 64],
            'three_way': three_way}


def _three_way_decision(policy_name: str, *, sequence_id: str, state_id: str,
                        availability: str, seed: int) -> dict:
    generator = np.random.default_rng(seed)
    if policy_name == 'fixed_32':
        action, mode, used_seed = 32, 'direct', None
    elif policy_name == 'random_threeway_direct':
        action, mode, used_seed = int(generator.choice([32, 48, 64])), 'direct', seed
    elif policy_name == 'random_threeway_extend':
        action = str(generator.choice(['shorten', 'accept', 'extend']))
        mode, used_seed = 'extend', seed
    else:
        raise ValueError('No frozen three-way confidence or learned selector is installed')
    decision = PolicyDecision('0.2', policy_name, mode, action, 'confidence-v1',
                              sequence_id, state_id, availability, used_seed)
    validate_decision(decision)
    return decision.to_dict()


@dataclass
class PolicyRun:
    snapshot: Any
    result: ChunkResult
    passes: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    costs: dict[str, Any]


def _fingerprint(snapshot: Any) -> str | None:
    if snapshot is None:
        return None
    digest = hashlib.sha256()
    digest.update(str(snapshot.state_id).encode())
    digest.update(str((snapshot.start_frame, snapshot.end_frame)).encode())
    for array in (snapshot.traj, snapshot.conf):
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _costs(passes: list[Any], overhead: float = 0.0) -> CostRecord:
    runtimes = [p.costs.get('runtime_s') for p in passes]
    peaks = [p.costs.get('peak_cuda_allocated_bytes') for p in passes]
    if any(x is not None and (not np.isfinite(x) or x < 0) for x in runtimes + peaks):
        raise ValueError('Pass costs must be finite and nonnegative')
    if any(p.costs.get('n_passes', 1) != 1 for p in passes):
        raise ValueError('Each ledger entry must describe exactly one tracker pass')
    measured = (all(p.costs.get('measured') is True for p in passes)
                and all(x is not None for x in runtimes + peaks))
    runtime = None if any(x is None for x in runtimes) else sum(runtimes) + overhead
    peak = None if any(x is None for x in peaks) else max(peaks, default=0) / 2**20
    return CostRecord(runtime_s=runtime, flops=None, peak_memory_mb=peak,
                      n_passes=len(passes), measured=measured,
                      notes='Includes every attempted pass, including rejected 48-frame passes, '
                            'plus measured feature/decision wall time. Peak memory uses MiB. '
                            'FLOPs unmeasured; loading and serialization excluded.')


def _candidate_view(snapshot: Any, chunk: Any, manifest: SequenceManifest,
                    source_ids: np.ndarray, input_state_id: str, config_id: str) -> ChunkResult:
    frames = source_ids[chunk.start:chunk.end + 1].tolist()
    result = ChunkResult(
        result_version=manifest.manifest_version, sequence_id=manifest.sequence_id, state_id=snapshot.state_id,
        config_id=config_id, length=chunk.length, overlap=manifest.overlap,
        candidate_start=frames[0], candidate_end=frames[-1], terminal=chunk.terminal,
        frame_ids=frames, query_ids=[q.query_id for q in manifest.queries],
        trajectories_global=np.asarray(chunk.traj_global), confidence=np.asarray(chunk.confidence),
        windows=[ChunkWindow(frames[0], frames[-1], chunk.length, 'candidate', chunk.terminal)],
        costs=_costs([chunk]), coordinate_frame=manifest.coordinate_frame,
        input_state_id=input_state_id,
    )
    validate_chunk_result(result)
    return result


def run_policy_session(
    session: Any,
    manifest: SequenceManifest,
    source_frame_ids: np.ndarray | list[int],
    policy_name: str,
    *,
    seed: int = 0,
    threshold: float | None = None,
    config_path: str | Path | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_pass: Callable[[int, Any, dict[str, Any]], None] | None = None,
) -> PolicyRun:
    """Run one complete policy rollout with source-frame IDs retained in exports.

    Confidence-direct bootstraps with a fixed 48-frame pass because no previous
    confidence exists at frame zero. Legacy extend mode accepts a terminal
    standard pass when no longer context remains. Three-way extend can still
    shorten a terminal 48-frame peek when more than 32 frames remain. Its
    observation frontier is retained even when the accepted span ends earlier.
    ``config_path`` is a frozen validation-selected config (or Part B's explicitly
    untuned placeholder); this executor never tunes thresholds or reads labels.
    """
    validate_manifest(manifest)
    contract = policy_contract(policy_name, manifest)
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    source_ids = np.asarray(source_frame_ids)
    if source_ids.ndim != 1 or source_ids.dtype.kind not in 'iu':
        raise ValueError('source_frame_ids must be an integer vector')
    if len(source_ids) != session.frame_count or source_ids.tolist() != manifest.frame_ids:
        raise ValueError('session, source frame IDs, and Part B manifest must agree')
    if len(source_ids) < 1 or (len(source_ids) > 1 and not np.all(np.diff(source_ids) == 1)):
        raise ValueError('Part B windows require contiguous source frames (stride 1)')
    if len(manifest.queries) != session.query_count:
        raise ValueError('session and manifest query counts differ')
    if manifest.overlap != 8:
        raise ValueError('this executor fixes overlap at 8')
    config = load_policy_config(config_path)
    diagnostic = _diagnostic_settings(policy_name, config) if policy_name in DIAGNOSTIC_POLICY_NAMES else None
    if policy_name == 'learned_direct' or diagnostic is not None:
        config.setdefault('low_confidence_threshold', 0.5)
        config.setdefault('lower_quantile', 0.25)
        config.setdefault('threshold_tuned', False)
    low_threshold = float(config['low_confidence_threshold'] if threshold is None else threshold)
    threshold_tuned = bool(config.get('threshold_tuned', False)) and (
        threshold is None or threshold == float(config['low_confidence_threshold']))
    lower_quantile = float(config['lower_quantile'])
    if not np.isfinite(low_threshold) or not 0 <= lower_quantile <= 1:
        raise ValueError('policy threshold must be finite and lower_quantile in [0,1]')
    emit = on_event or (lambda event: None)
    initial_state_id = f'{manifest.sequence_id}:initial:seed-{seed}'
    snapshot = None
    previous_view = None
    ledger: list[dict[str, Any]] = []
    raw_passes: list[Any] = []
    decisions: list[dict[str, Any]] = []
    overhead = 0.0
    accepted_history: list[dict[str, Any]] = []
    verification_action = {'verification_accept': 'accept', 'verification_extend': 'extend',
                           'verification_shorten': 'shorten'}.get(policy_name)
    mode = 'extend' if policy_name.endswith('_extend') or verification_action else 'direct'
    furthest_observed = -1
    execution_started = time.perf_counter()

    def complete_decision(detail, input_id):
        detail = dict(detail)
        for key, value in {'policy_version': contract['policy_version'], 'policy_name': policy_name,
                           'feature_version': 'confidence-v1', 'sequence_id': manifest.sequence_id,
                           'state_id': input_id, 'seed': None}.items():
            detail.setdefault(key, value)
        PolicyDecision.from_dict(detail)
        return detail

    def infer(incoming: Any, requested: int, stage: str) -> tuple[Any, ChunkResult, int]:
        nonlocal furthest_observed
        before = _fingerprint(incoming)
        emit({'event': 'pass_started', 'pass_index': len(ledger), 'stage': stage,
              'requested_length': requested,
              'input_state_id': initial_state_id if incoming is None else incoming.state_id})
        attempted = time.perf_counter()
        try:
            candidate = session.initial(requested) if incoming is None else session.advance(incoming, requested)
        except Exception as error:
            emit({'event': 'pass_failed', 'pass_index': len(ledger), 'stage': stage,
                  'requested_length': requested, 'wall_seconds': time.perf_counter() - attempted,
                  'partial_costs': dict(getattr(error, 'partial_costs', {})),
                  'error_type': type(error).__name__, 'error': str(error)})
            raise
        if _fingerprint(incoming) != before:
            raise RuntimeError('Tracker session mutated the incoming snapshot')
        chunk = candidate.passes[-1]
        expected_start = 0 if incoming is None else incoming.end_frame - manifest.overlap + 1
        expected_end = min(expected_start + requested - 1, session.frame_count - 1)
        if (chunk.start, chunk.end, chunk.length) != (expected_start, expected_end, expected_end - expected_start + 1):
            raise RuntimeError('Tracker returned a window inconsistent with the requested action')
        if incoming is not None:
            if candidate.end_frame <= incoming.end_frame:
                raise RuntimeError('Tracker window did not advance')
            committed = incoming.committed_until + 1
            if not (np.array_equal(candidate.traj[:committed], incoming.traj[:committed], equal_nan=True)
                    and np.array_equal(candidate.conf[:committed], incoming.conf[:committed], equal_nan=True)):
                raise RuntimeError('Tracker revised the committed prediction prefix')
        number = len(ledger)
        furthest_observed = max(furthest_observed, chunk.end)
        input_id = initial_state_id if incoming is None else incoming.state_id
        view = _candidate_view(candidate, chunk, manifest, source_ids, input_id,
                               f'{policy_name}:pass-{number:04d}')
        entry = {'pass_index': number, 'stage': stage, 'input_state_id': input_id,
                 'output_state_id': candidate.state_id, 'requested_length': requested,
                 'window': {'model_start': chunk.start, 'model_end': chunk.end,
                            'source_start': int(source_ids[chunk.start]),
                            'source_end': int(source_ids[chunk.end]),
                            'length': chunk.length, 'terminal': chunk.terminal},
                 'accepted': False, 'costs': dict(chunk.costs),
                 'furthest_observed_model_frame': furthest_observed,
                 'furthest_observed_source_frame': int(source_ids[furthest_observed])}
        raw_passes.append(chunk)
        ledger.append(entry)
        if on_pass:
            on_pass(number, chunk, entry)
        emit({'event': 'pass_inferred', **entry})
        return candidate, view, number

    while snapshot is None or snapshot.end_frame < session.frame_count - 1:
        step = len(decisions)
        step_seed = int(np.random.SeedSequence([seed, step]).generate_state(1)[0])
        incoming = snapshot
        incoming_id = initial_state_id if incoming is None else incoming.state_id
        decision_started = time.perf_counter()
        scheduler_inputs = None
        if mode == 'direct':
            features = None
            if diagnostic is not None:
                detail = _diagnostic_decision(policy_name, diagnostic, step)
                choice = int(detail['action'])
            elif policy_name in {'confidence_direct', 'learned_direct'} and previous_view is None:
                choice = 48
                detail = {'mode': 'direct', 'action': choice, 'availability': 'previous_accepted',
                          'reason': 'bootstrap_fixed_48_no_previous_confidence'}
            elif policy_name in THREE_WAY_POLICY_NAMES:
                detail = _three_way_decision(policy_name, sequence_id=manifest.sequence_id,
                                             state_id=incoming_id, availability='previous_accepted',
                                             seed=step_seed)
                choice = int(detail['action'])
            else:
                if previous_view is not None and policy_name == 'confidence_direct':
                    features = extract_confidence_features(previous_view, 'previous_accepted',
                                                           low_threshold=low_threshold,
                                                           lower_quantile=lower_quantile).to_dict()
                history = accepted_history[:-1][-2:] if policy_name == 'learned_direct' else accepted_history[-2:]
                if policy_name == 'learned_direct':
                    # The finished chunk the scheduler reads is accepted_history[-1].
                    scheduler_inputs = {
                        'current': _public_chunk(accepted_history[-1]) if accepted_history else None,
                        'history': [_public_chunk(chunk) for chunk in history],
                    }
                detail = decide(policy_name, sequence_id=manifest.sequence_id, state_id=incoming_id,
                                availability='previous_accepted', result=previous_view,
                                threshold=threshold, seed=step_seed, config_path=config_path,
                                previous_chunks=history).to_dict()
                choice = int(detail['action'])
            detail = complete_decision(detail, incoming_id)
            elapsed = time.perf_counter() - decision_started
            overhead += elapsed
            chosen, view, chosen_index = infer(incoming, choice, 'direct')
            standard_index = None
        else:
            # No candidate data is available before this pass; infer from exactly incoming.
            standard, standard_view, standard_index = infer(incoming, 48, 'standard')
            decision_started = time.perf_counter()
            features = None
            remaining = session.frame_count - (0 if incoming is None else incoming.end_frame - manifest.overlap + 1)
            no_meaningful_retry = (remaining <= 32 if contract['three_way']
                                   else standard.end_frame == session.frame_count - 1)
            if no_meaningful_retry:
                detail = {'mode': 'extend', 'action': 'accept', 'availability': 'standard_pass',
                          'reason': ('all_terminal_actions_have_identical_context' if contract['three_way']
                                     else 'terminal_standard_pass_has_no_additional_context')}
            elif verification_action:
                detail = {'mode': 'extend', 'action': verification_action,
                          'availability': 'standard_pass', 'policy_name': policy_name,
                          'reason': 'scripted_integration_verification_only'}
            elif policy_name == 'random_threeway_extend':
                detail = _three_way_decision(policy_name, sequence_id=manifest.sequence_id,
                                             state_id=incoming_id, availability='standard_pass',
                                             seed=step_seed)
            else:
                if policy_name == 'confidence_extend':
                    features = extract_confidence_features(standard_view, 'standard_pass',
                                                           low_threshold=low_threshold,
                                                           lower_quantile=lower_quantile).to_dict()
                detail = decide(policy_name, sequence_id=manifest.sequence_id, state_id=incoming_id,
                                availability='standard_pass', result=standard_view,
                                threshold=threshold, seed=step_seed, config_path=config_path).to_dict()
            detail = complete_decision(detail, incoming_id)
            elapsed = time.perf_counter() - decision_started
            overhead += elapsed
            if detail['action'] == 'extend':
                chosen, view, chosen_index = infer(incoming, 64, 'extension')
            elif detail['action'] == 'shorten':
                chosen, view, chosen_index = infer(incoming, 32, 'shortening')
            else:
                chosen, view, chosen_index = standard, standard_view, standard_index
        ledger[chosen_index]['accepted'] = True
        record = {'decision_index': step, 'input_state_id': incoming_id,
                  'decision': detail, 'features': features, 'scheduler_inputs': scheduler_inputs,
                  'decision_seconds': elapsed,
                  'standard_pass_index': standard_index, 'accepted_pass_index': chosen_index,
                  'furthest_observed_model_frame': furthest_observed,
                  'furthest_observed_source_frame': int(source_ids[furthest_observed]),
                  'accepted_model_endpoint': chosen.end_frame,
                  'accepted_source_endpoint': int(source_ids[chosen.end_frame]),
                  'observed_beyond_accepted_frames': max(0, furthest_observed - chosen.end_frame)}
        decisions.append(record)
        emit({'event': 'decision_committed', **record})
        if policy_name == 'learned_direct' and int(view.length) in SIX_WAY_LENGTHS:
            finished = extract_confidence_features(
                view, 'previous_accepted', low_threshold=low_threshold, lower_quantile=lower_quantile)
            if not finished.missing:
                partner = accepted_history[-1] if accepted_history else None
                previous = None
                if partner and partner.get('traj_tail') is not None:
                    previous = (partner['frame_tail'], partner['traj_tail'])
                from adaptive_point4d.features import track_summaries
                summaries = track_summaries(
                    view.trajectories_global, view.confidence, view.frame_ids, previous)
                accepted_history.append({
                    'confidence_median': finished.confidence_median,
                    'confidence_lower_quantile': finished.confidence_lower_quantile,
                    'low_confidence_fraction': finished.low_confidence_fraction,
                    'chosen_length': int(view.length),
                    **summaries,
                    'frame_tail': [int(frame) for frame in view.frame_ids[-8:]],
                    'traj_tail': np.asarray(view.trajectories_global[-8:], dtype=float).tolist(),
                })
        snapshot, previous_view = chosen, view

    assert snapshot is not None
    chosen_passes = list(snapshot.passes)
    windows = [ChunkWindow(int(source_ids[p.start]), int(source_ids[p.end]), p.length,
                           'fixed', p.terminal) for p in chosen_passes]
    total = _costs(raw_passes, overhead)
    pass_runtime = total.runtime_s - overhead if total.runtime_s is not None else None
    execution_wall = time.perf_counter() - execution_started
    # Charge actual orchestration, immutable-state copies, monitoring, and raw-pass
    # serialization as well as model work. Loading happens before this function.
    if total.runtime_s is not None:
        total.runtime_s = execution_wall
    total.notes = ('Full policy execution wall time, including all attempted passes, '
                   'state handling, feature/decision overhead, and raw-pass callbacks. '
                   'Model loading and final export serialization excluded. '
                   'Peak memory uses MiB; FLOPs unmeasured.')
    result = ChunkResult(
        result_version=contract['result_version'], sequence_id=manifest.sequence_id, state_id=snapshot.state_id,
        config_id=policy_name, length=chosen_passes[0].length, overlap=manifest.overlap,
        candidate_start=windows[0].start, candidate_end=windows[0].end,
        terminal=windows[-1].terminal, frame_ids=source_ids.tolist(),
        query_ids=[q.query_id for q in manifest.queries], trajectories_global=np.asarray(snapshot.traj),
        confidence=np.asarray(snapshot.conf), windows=windows, costs=total,
        coordinate_frame=manifest.coordinate_frame, input_state_id=initial_state_id,
        optional_signals={'policy_execution': {'mode': mode, 'seed': seed,
                          'runtime_scope': 'full_policy_execution_wall',
                          'threshold_tuned': threshold_tuned if policy_name.startswith('confidence_') else False,
                          'low_confidence_threshold': low_threshold if policy_name.startswith('confidence_') else None,
                          'verification_only': bool(verification_action),
                          'policy_version': contract['policy_version'],
                          'candidate_lengths': contract['candidate_lengths'],
                          'decision_timing': 'after_48_peek' if mode == 'extend' else 'before_candidate',
                          'source_frame_mapping': 'source IDs retained; engine uses clip-local indices'}},
    )
    validate_chunk_result(result)
    def peak(key):
        values = [p.costs.get(key) for p in raw_passes]
        if any(x is None for x in values):
            return None
        if any(not np.isfinite(x) or x < 0 for x in values):
            raise ValueError('Pass memory must be finite and nonnegative')
        return max(values, default=0)

    costs = {'runtime_s': total.runtime_s, 'runtime_scope': 'full_policy_execution_wall',
             'inference_pass_seconds': pass_runtime,
             'feature_decision_seconds': overhead,
             'orchestration_wall_seconds': execution_wall,
             'n_passes': total.n_passes, 'n_accepted_passes': len(chosen_passes),
             'n_rejected_passes': sum(not p['accepted'] for p in ledger),
             'peak_cuda_allocated_bytes': peak('peak_cuda_allocated_bytes'),
             'peak_cuda_reserved_bytes': peak('peak_cuda_reserved_bytes'),
             'encoded_frames_all_passes': sum(p.length for p in raw_passes),
             'max_observed_beyond_accepted_frames': max(d['observed_beyond_accepted_frames'] for d in decisions),
             'measured': total.measured, 'flops': None}
    return PolicyRun(snapshot, result, ledger, decisions, costs)
