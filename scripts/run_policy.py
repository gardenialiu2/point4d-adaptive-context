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


def main() -> None:
    from adaptive_point4d.contracts import SequenceManifest
    from adaptive_point4d.inputs import load_inputs
    from adaptive_point4d.paired_runner import validate_execution_inputs
    from adaptive_point4d.policies import load_policy_config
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
    args = parser.parse_args()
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
    try:
        record['runner_commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        record['runner_dirty'] = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
        record['upstream_lock'] = json.loads((ROOT / 'configs/upstream.json').read_text())
        config = load_policy_config(args.policy_config)
        effective_tuned = bool(config.get('threshold_tuned', False)) and (
            args.threshold is None or args.threshold == float(config['low_confidence_threshold']))
        record['policy_config'] = config
        record['policy_config_path'] = str(args.policy_config.resolve()) if args.policy_config else 'configs/policy_defaults.json'
        record['effective_threshold_tuned'] = effective_tuned
        if args.policy in VERIFICATION_POLICIES:
            record['evaluation_status'] = 'scripted integration verification only; no confidence threshold or learned scheduler'
            record['effective_threshold_tuned'] = False
        if args.policy.startswith('confidence_') and not effective_tuned and not args.allow_untuned:
            raise ValueError('Confidence threshold is untuned. Supply a frozen tuned policy config, or use --allow-untuned only for implementation verification.')
        if args.policy.startswith('confidence_') and not effective_tuned:
            record['evaluation_status'] = 'exploratory untuned policy; not a validation-selected held-out result'
        prepared = time.perf_counter()
        manifest = SequenceManifest.from_dict(json.loads(args.sequence_manifest.read_text()))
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
        _write_json(path, record)
        if args.dry_run:
            record['status'] = 'inputs_validated_no_inference'
            _write_json(path, record)
            print(json.dumps({'status': record['status'], 'frames': len(images), 'queries': len(uv)}))
            return
        import torch
        from adaptive_point4d.backbone import load_frozen
        from adaptive_point4d.handoff import TrackerSession
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        started = time.perf_counter()
        model, hardware = load_frozen(args.upstream_root, args.checkpoint, record['upstream_lock'])
        record.update(hardware=hardware, model_loading_seconds=time.perf_counter() - started)
        _write_json(path, record)
        raw_dir = args.output / 'passes'
        raw_dir.mkdir()

        def save_pass(number, chunk, entry):
            target = raw_dir / f'pass-{number:04d}.npz'
            with target.open('xb') as stream:
                np.savez_compressed(stream, traj_global=chunk.traj_global, pred_local=chunk.pred_local,
                                    conf=chunk.confidence, query_uv=uv, query_ids=query_ids,
                                    model_frame_ids=np.arange(chunk.start, chunk.end + 1),
                                    frame_ids=frame_ids[chunk.start:chunk.end + 1])
            _write_json(raw_dir / f'pass-{number:04d}.json', entry)

        def save_event(event):
            if event['event'] == 'decision_committed':
                selected = raw_dir / f"pass-{event['accepted_pass_index']:04d}.json"
                metadata = json.loads(selected.read_text())
                metadata['accepted'] = True
                _write_json(selected, metadata)
            with (args.output / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(event, allow_nan=False) + '\n')
                stream.flush()

        session = TrackerSession(model, images, uv, overlap=manifest.overlap)
        outcome = run_policy_session(session, manifest, frame_ids, args.policy, seed=args.seed,
                                     threshold=args.threshold, config_path=args.policy_config,
                                     on_event=save_event, on_pass=save_pass)
        # Reject measured claims if a fake/test backend was accidentally supplied.
        outcome.result.costs.require_measured()
        serialization = time.perf_counter()
        np.savez_compressed(args.output / 'tracks.npz', traj=outcome.snapshot.traj,
                            conf=outcome.snapshot.conf, query_uv=uv, query_ids=query_ids,
                            frame_ids=frame_ids, model_frame_ids=np.arange(len(images)))
        _write_json(args.output / 'chunk_result.json', outcome.result.to_dict())
        record.update(status='completed', costs=outcome.costs, decisions=outcome.decisions,
                      passes=outcome.passes, selected_windows=[w.to_dict() for w in outcome.result.windows],
                      nonfinite_trajectory_values=int((~np.isfinite(outcome.snapshot.traj)).sum()),
                      nonfinite_confidence_values=int((~np.isfinite(outcome.snapshot.conf)).sum()),
                      outputs={'tracks': 'tracks.npz', 'part_b_result': 'chunk_result.json'},
                      serialization_seconds=time.perf_counter() - serialization,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        _write_json(path, record)
        print(json.dumps({'status': 'completed', 'policy': args.policy, 'costs': outcome.costs}, indent=2))
    except Exception as error:
        record.update(status='failed', error_type=type(error).__name__, error=str(error))
        _write_json(path, record)
        raise


if __name__ == '__main__':
    main()
