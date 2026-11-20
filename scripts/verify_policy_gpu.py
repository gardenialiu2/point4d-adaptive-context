#!/usr/bin/env python3
"""Bounded real-model verification of fixed and scripted extension execution.

One model is loaded once. Each of four cases gets a fresh tracker session.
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
    digest.update(str((snapshot.state_id, snapshot.start_frame, snapshot.end_frame)).encode())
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
                         length: int, seed: int):
    """Reject cached reference reuse unless identity/provenance matches exactly."""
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
        tracks_path = path / artifact['file']
        if hashlib.sha256(tracks_path.read_bytes()).hexdigest() != artifact.get('sha256'):
            raise ValueError('Saved tracker reference artifact checksum differs')
        recorded_input = record
        frame_key = 'source_frame_ids'
        previous_costs = reference_check.get('reference_costs')
    else:
        if (record.get('status') != 'completed' or record.get('chunk_size') != length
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


def verify_policy_run(output: Path, *, input_loader: Callable, model_loader: Callable,
                      reference_runner: Callable, session_factory: Callable,
                      seed: int = 0, atol: float = DEFAULT_ATOL, rtol: float = DEFAULT_RTOL,
                      saved_references: dict[int, Path] | None = None,
                      reset_rng: Callable | None = None, require_real: bool = True) -> dict:
    """Injectable orchestration for bounded GPU runs and CPU control-flow tests."""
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
        if seed < 0 or not (np.isfinite(atol) and np.isfinite(rtol)) or min(atol, rtol) < 0:
            raise ValueError('Seed/tolerances must be finite and nonnegative')
        inputs = input_loader()
        validate_manifest(inputs.manifest)
        validate_execution_inputs(inputs.images, inputs.query_uv, inputs.query_ids, inputs.frame_ids, inputs.manifest)
        if len(inputs.images) != 120 or len(inputs.query_uv) > MAX_QUERIES:
            raise ValueError('Policy verification requires exactly 120 frames and at most 32 queries')
        record.update(input=inputs.input_info, frame_ids=inputs.frame_ids.tolist(),
                      query_ids=inputs.query_ids.tolist(), sequence_manifest=inputs.manifest.to_dict())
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
        for length in (48, 64):
            rng(seed)
            if saved_references and length in saved_references:
                traj, conf, costs = load_saved_reference(saved_references[length], inputs, hardware, length, seed)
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
        for name in CASES:
            current_case = name
            rng(seed)
            case_dir = output / name
            case_dir.mkdir()
            raw_dir = case_dir / 'passes'
            raw_dir.mkdir()
            case_record = {'status': 'started', 'policy': name, 'started_utc': datetime.now(timezone.utc).isoformat()}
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
                outcome = run_policy_session(audit, inputs.manifest, inputs.frame_ids, name, seed=seed,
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
                if name in ('fixed_48', 'fixed_64'):
                    expected_traj, expected_conf = references[48 if name == 'fixed_48' else 64]
                    comparison_label = f'{name}_vs_upstream'
                else:
                    fixed_name = 'fixed_48' if name == 'verification_accept' else 'fixed_64'
                    expected_traj = outcomes[fixed_name].snapshot.traj
                    expected_conf = outcomes[fixed_name].snapshot.conf
                    comparison_label = f'{name}_vs_{fixed_name}'
                for array_name, actual, expected in [('traj', outcome.snapshot.traj, expected_traj),
                                                     ('conf', outcome.snapshot.conf, expected_conf)]:
                    check = compare_arrays(actual, expected, label=f'{comparison_label}_{array_name}',
                                           atol=atol, rtol=rtol)
                    record['checks'].append(check)
                    write_json(manifest_path, record)
                if name == 'verification_accept' and outcome.costs['n_rejected_passes'] != 0:
                    raise AssertionError('Always-accept unexpectedly rejected a pass')
                if name == 'verification_extend':
                    record['checks'].append({'label': 'extension_ledger', **verify_extension_ledger(outcome)})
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='Exactly 120-frame Part A input manifest')
    parser.add_argument('--sequence-manifest', type=Path, required=True, help='Matching Part B source-frame/query contract')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-48', type=Path, help='Optional exact-input saved fixed-48 baseline directory')
    parser.add_argument('--reference-64', type=Path, help='Optional exact-input saved fixed-64 baseline directory')
    parser.add_argument('--upstream-root', type=Path, default=ROOT / 'third_party/Point4D')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/point4d_final.pt')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--atol', type=float, default=DEFAULT_ATOL)
    parser.add_argument('--rtol', type=float, default=DEFAULT_RTOL)
    args = parser.parse_args()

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

    saved = {length: path for length, path in [(48, args.reference_48), (64, args.reference_64)] if path}
    result = verify_policy_run(args.output, input_loader=inputs, model_loader=model_loader,
                               reference_runner=reference, session_factory=session, seed=args.seed,
                               atol=args.atol, rtol=args.rtol, saved_references=saved,
                               reset_rng=seed_rng, require_real=True)
    print(json.dumps({'status': result['status'], 'checks': len(result['checks']),
                      'model_load_count': result['model_load_count'], 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
