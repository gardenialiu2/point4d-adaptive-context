#!/usr/bin/env python3
"""Execute a frozen Part B policy on one real sequence; never load annotations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main(argv=None) -> None:
    from adaptive_point4d.contracts import SequenceManifest
    from adaptive_point4d.inputs import load_inputs
    from adaptive_point4d.paired_runner import validate_execution_inputs
    from adaptive_point4d.policies import load_policy_config, validate_sixway_config
    from adaptive_point4d.runner import EXECUTION_POLICY_NAMES, VERIFICATION_POLICIES, policy_contract, run_policy_session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='Part A input manifest')
    parser.add_argument('--sequence-manifest', type=Path, required=True, help='Part B sequence/query contract; annotations are not opened')
    parser.add_argument('--policy', choices=EXECUTION_POLICY_NAMES, required=True)
    parser.add_argument('--policy-config', type=Path)
    parser.add_argument('--threshold', type=float, help='Explicit frozen threshold; recorded as an override')
    parser.add_argument('--allow-untuned', action='store_true', help='Allow placeholder confidence threshold for implementation checks only')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True, help='New directory, never overwritten')
    parser.add_argument('--upstream-root', type=Path, default=ROOT / 'third_party/Point4D')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/point4d_final.pt')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--measurement-protocol', type=Path, help='Frozen versioned measurement protocol JSON')
    parser.add_argument('--repeat-id', type=int, choices=[0, 1, 2])
    parser.add_argument('--config-id', help='Immutable configuration ID, defaults to policy name')
    parser.add_argument('--warmup-runs', type=int, help='Separate same-policy warmups; must match measurement protocol')
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'schema_version': 1, 'status': 'started', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'python': platform.python_version(), 'platform': platform.platform(), 'policy': args.policy,
              'seed': args.seed, 'dry_run': args.dry_run, 'allow_untuned': args.allow_untuned,
              'threshold_override': args.threshold, 'annotations_loaded': False,
              'coordinate_system': 'first selected frame camera coordinates; predicted scale',
              'evaluation_status': 'unscored; score exported predictions separately',
              'events_file': 'events.jsonl', 'raw_pass_directory': 'passes'}
    path = args.output / 'run.json'
    _write_json(path, record)
    stage = 'input_preparation'
    measurement_started = None
    try:
        from adaptive_point4d.measurement_provenance import (
            PolicyArtifactJournal, build_effective_config, canonical_sha256, file_sha256,
            input_signature, load_measurement_protocol, source_snapshot,
        )
        protocol = load_measurement_protocol(args.measurement_protocol) if args.measurement_protocol else None
        if protocol is not None and args.repeat_id is None:
            raise ValueError('Comparable measurement requires --repeat-id')
        if protocol is None and args.repeat_id is not None:
            raise ValueError('--repeat-id requires a measurement protocol')
        if protocol is not None and args.repeat_id >= len(protocol['repeat_seeds']):
            raise ValueError('repeat-id is outside the frozen protocol')
        warmups = protocol['warmup_runs'] if protocol else (args.warmup_runs or 0)
        if args.warmup_runs is not None and args.warmup_runs != warmups:
            raise ValueError('warmup-runs differs from frozen measurement protocol')
        if type(warmups) is not int or warmups < 0:
            raise ValueError('warmup-runs must be nonnegative')
        if protocol and args.seed != protocol['repeat_seeds'][args.repeat_id]:
            raise ValueError('CLI seed differs from frozen repeat-seed schedule')
        record.update(config_id=args.config_id or args.policy, warmup_runs=warmups,
                      measurement_phase='measurement' if protocol else 'exploratory', repeat_id=args.repeat_id)
        if protocol:
            record['measurement_protocol'] = protocol
            record['measurement_protocol_sha256'] = canonical_sha256(protocol)
        record['runner_commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        record['runner_dirty'] = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
        record['upstream_lock'] = json.loads((ROOT / 'configs/upstream.json').read_text())
        config = load_policy_config(args.policy_config)
        if config.get('synthetic') and not args.dry_run:
            raise ValueError('Synthetic candidate configurations cannot launch research inference')
        effective_tuned = bool(config.get('threshold_tuned', False)) and (
            args.threshold is None or args.threshold == float(config['low_confidence_threshold']))
        record['policy_config'] = config
        record['policy_config_path'] = str(args.policy_config.resolve()) if args.policy_config else 'configs/policy_defaults.json'
        record['effective_threshold_tuned'] = effective_tuned
        if args.policy in VERIFICATION_POLICIES:
            record['evaluation_status'] = 'scripted integration verification only; no confidence threshold or learned scheduler'
            record['effective_threshold_tuned'] = False
        manifest = SequenceManifest.from_dict(json.loads(args.sequence_manifest.read_text()))
        validation_candidate = (config.get('validation_candidate') is True and manifest.split == 'val'
                                and manifest.manifest_version == '0.3')
        if config.get('validation_candidate') is True and manifest.split != 'val':
            raise ValueError('Validation candidate configs cannot run on train/test')
        if manifest.manifest_version == '0.3' and manifest.split == 'test':
            from adaptive_point4d.scheduler_validation import validate_test_deployment
            validate_test_deployment(args.policy, config)
        if manifest.manifest_version == '0.3':
            if args.threshold is not None:
                raise ValueError('Six-way policies require frozen configuration, no threshold override')
            validate_sixway_config(args.policy, config)
            if args.policy == 'learned_direct' and not args.dry_run:
                from adaptive_point4d.scheduler import load_scheduler
                if load_scheduler(config['scheduler_path']).get('measured') is not True:
                    raise ValueError('Research inference requires a scheduler trained on measured labels')
        if args.policy.startswith('confidence_') and not effective_tuned and not args.allow_untuned and not validation_candidate:
            raise ValueError('Confidence threshold is untuned. Supply a frozen tuned policy config, or use --allow-untuned only for implementation verification.')
        if args.policy.startswith('confidence_') and not effective_tuned and not validation_candidate:
            record['evaluation_status'] = 'exploratory untuned policy; not a validation-selected held-out result'
        prepared = time.perf_counter()
        record['policy_contract'] = policy_contract(args.policy, manifest)
        if not args.policy.startswith('confidence_'):
            record['effective_threshold_tuned'] = False
            record['threshold_usage'] = 'none; fixed/random/scripted execution does not use a confidence threshold'
        images, uv, query_ids, frame_ids, input_info = load_inputs(args.manifest)
        validate_execution_inputs(images, uv, query_ids, frame_ids, manifest)
        record.update(sequence_id=manifest.sequence_id, split=manifest.split, frame_count=len(images),
                      query_count=len(uv), input=input_info, input_preparation_seconds=time.perf_counter() - prepared,
                      sequence_manifest_sha256=hashlib.sha256(args.sequence_manifest.read_bytes()).hexdigest(),
                      sequence_manifest=manifest.to_dict())
        record['input_signature'] = input_signature(input_info, frame_ids, query_ids, uv, images.shape[1:3])
        source = source_snapshot(require_clean=bool(protocol and not args.dry_run))
        record['source_provenance'] = source
        record['measurement_eligible'] = False
        if protocol:
            effective = build_effective_config(record['config_id'], args.policy, config, protocol,
                                               manifest.manifest_version, args.threshold, args.allow_untuned)
            _write_json(args.output / 'effective_config.json', effective)
            record.update(effective_config=effective, config_sha256=canonical_sha256(effective),
                          effective_config_file_sha256=file_sha256(args.output / 'effective_config.json'))
        _write_json(path, record)
        if args.dry_run:
            record['status'] = 'inputs_validated_no_inference'
            _write_json(path, record)
            print(json.dumps({'status': record['status'], 'frames': len(images), 'queries': len(uv)}))
            return
        import torch
        from adaptive_point4d.backbone import load_frozen
        from adaptive_point4d.handoff import TrackerSession
        import random
        def reset_rng():
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        reset_rng()
        stage = 'model_loading'
        started = time.perf_counter()
        model, hardware = load_frozen(args.upstream_root, args.checkpoint, record['upstream_lock'])
        record.update(hardware=hardware, model_loading_seconds=time.perf_counter() - started)
        _write_json(path, record)
        from adaptive_point4d.handoff import Point4DBackend
        from adaptive_point4d.cost_objective import RUNTIME_SCOPE
        probe = TrackerSession(model, images, uv, overlap=manifest.overlap)
        backend_real = type(probe.backend) is Point4DBackend and probe.backend.measured is True
        record['tracker_settings'] = {'overlap': manifest.overlap, 'overlap_strategy': probe.overlap_strategy,
                                      'image_hw': list(images.shape[1:3])}
        record['execution_backend'] = {'kind': 'point4d_cuda' if backend_real else 'synthetic_or_unknown',
                                       'measured_backend': backend_real,
                                       'class': type(probe.backend).__module__ + '.' + type(probe.backend).__qualname__}
        if protocol and (not backend_real or not hardware.get('gpu_uuid')):
            raise ValueError('Comparable measurement needs real Point4D CUDA backend and actual GPU UUID')
        if protocol and record['tracker_settings'] != effective['tracker_settings']:
            raise ValueError('Actual tracker settings differ from frozen measurement configuration')
        record['measurement_eligible'] = bool(protocol and backend_real and hardware.get('gpu_uuid') and source['clean'])
        record['runtime_scope'] = RUNTIME_SCOPE
        record['warmup_records'] = []
        _write_json(path, record)
        del probe
        for index in range(warmups):
            stage = 'warmup'
            folder = args.output / f'warmup-{index:02d}'
            journal = PolicyArtifactJournal(folder, uv, query_ids, frame_ids)
            reset_rng()
            session = TrackerSession(model, images, uv, overlap=manifest.overlap)
            warmup = run_policy_session(session, manifest, frame_ids, args.policy, seed=args.seed,
                                        threshold=args.threshold, config_path=args.policy_config,
                                        frozen_config=config,
                                        on_event=journal.on_event, on_pass=journal.on_pass)
            warmup.result.costs.require_measured()
            _write_json(folder / 'run.json', {'status': 'completed', 'measurement_phase': 'warmup',
                        'config_id': record['config_id'], 'policy': args.policy, 'seed': args.seed,
                        'sequence_id': record['sequence_id'], 'policy_contract': record['policy_contract'],
                        'effective_config': record.get('effective_config'),
                        'config_sha256': record.get('config_sha256'),
                        'measurement_protocol_sha256': record.get('measurement_protocol_sha256'),
                        'fresh_tracker_session': True, 'rng_reset_before_execution': True,
                        'costs': warmup.costs, 'passes': warmup.passes, 'decisions': warmup.decisions})
            record['warmup_records'].append({'output': folder.name, 'costs': warmup.costs})
            _write_json(path, record)
        stage = 'measurement_initialization'
        journal = PolicyArtifactJournal(args.output, uv, query_ids, frame_ids)
        reset_rng()
        session = TrackerSession(model, images, uv, overlap=manifest.overlap)
        record.update(fresh_tracker_session=True, rng_reset_before_execution=True)
        _write_json(path, record)
        stage = 'measurement'
        measurement_started = time.perf_counter()
        from adaptive_point4d.memory_sampling import PolicyMemorySampler
        sampler = PolicyMemorySampler(lambda: {'allocated_bytes': torch.cuda.memory_allocated(),
                                               'reserved_bytes': torch.cuda.memory_reserved()})
        sampler.start()
        outcome = None
        try:
            outcome = run_policy_session(session, manifest, frame_ids, args.policy, seed=args.seed,
                                     threshold=args.threshold, config_path=args.policy_config, frozen_config=config,
                                     on_event=journal.on_event, on_pass=journal.on_pass)
        finally:
            bounds = ((outcome.costs['execution_window_start_s'], outcome.costs['execution_window_end_s'])
                      if outcome is not None else None)
            memory_summary = sampler.stop(bounds)
            _write_json(args.output / 'memory_samples.json', {'summary': memory_summary, 'samples': sampler.samples})
            record['memory_sampling'] = memory_summary
            _write_json(path, record)
        # Reject measured claims if a fake/test backend was accidentally supplied.
        outcome.result.costs.require_measured()
        if manifest.manifest_version == '0.3':
            validate_sixway_config(args.policy, config)
            if manifest.split == 'test':
                validate_test_deployment(args.policy, config)
        stage = 'final_export'
        if protocol and source_snapshot(require_clean=True) != source:
            raise ValueError('Source changed during the measured execution')
        serialization = time.perf_counter()
        np.savez_compressed(args.output / 'tracks.npz', traj=outcome.snapshot.traj,
                            conf=outcome.snapshot.conf, query_uv=uv, query_ids=query_ids,
                            frame_ids=frame_ids, model_frame_ids=np.arange(len(images)))
        _write_json(args.output / 'chunk_result.json', outcome.result.to_dict())
        record.update(status='completed', costs=outcome.costs, decisions=outcome.decisions,
                      fresh_tracker_session=True, rng_reset_before_execution=True,
                      passes=outcome.passes, selected_windows=[w.to_dict() for w in outcome.result.windows],
                      nonfinite_trajectory_values=int((~np.isfinite(outcome.snapshot.traj)).sum()),
                      nonfinite_confidence_values=int((~np.isfinite(outcome.snapshot.conf)).sum()),
                      outputs={'tracks': 'tracks.npz', 'part_b_result': 'chunk_result.json'},
                      serialization_seconds=time.perf_counter() - serialization,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        _write_json(path, record)
        print(json.dumps({'status': 'completed', 'policy': args.policy, 'costs': outcome.costs}, indent=2))
    except Exception as error:
        record.update(status='failed', failure_stage=stage,
                      failure_kind='oom' if type(error).__name__ in ('OutOfMemoryError', 'CUDAOutOfMemoryError') else 'failed',
                      error_type=type(error).__name__, error=str(error),
                      partial_costs=dict(getattr(error, 'partial_costs', {})))
        if stage == 'measurement' and measurement_started is not None:
            failure = {'schema_version': 1, 'kind': 'policy_execution_failure_v1',
                       'measurement_phase': 'measurement', 'error_type': type(error).__name__, 'error': str(error),
                       'failed_policy_execution_wall_s': time.perf_counter() - measurement_started,
                       'partial_costs': dict(getattr(error, 'partial_costs', {}))}
            _write_json(args.output / 'execution_failure.json', failure)
            record['execution_failure_sha256'] = hashlib.sha256((args.output / 'execution_failure.json').read_bytes()).hexdigest()
        _write_json(path, record)
        raise


if __name__ == '__main__':
    main()
