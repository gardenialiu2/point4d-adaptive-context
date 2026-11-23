#!/usr/bin/env python3
"""Five-scene fixed-context validation comparison; no scheduler changes.

Run against a frozen five-scene cohort, optionally assigning a subset of scenes
to one GPU. Every assigned scene runs all six lengths on that GPU, with one
warmup and three measurements. Each job uses a fresh worker process.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import os
import random
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (32, 48, 64, 80, 96, 128)
CHECKPOINT_SHA256 = 'dacdabdd8678da9f247f6ac51aefcd1771a94af4b677166a5683b6971c4950cb'
ARCHIVE_SHA256 = 'bda1d3b680b27c9160a879d17ada16aa8771ef9b472fb9120733eaf6ca7b9a84'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checksums(out):
    write_json(out / 'SHA256SUMS.json', {
        p.name: sha(p) for p in sorted(out.iterdir())
        if p.is_file() and p.name != 'SHA256SUMS.json'
    })


def valid_repetition(row):
    score = row['score']
    epe = score['epe']
    return (row['all_finite'] and score['n_missing_pred'] == 0
            and score['n_valid'] > 0 and score['scale_defined']
            and isinstance(epe, (int, float)) and math.isfinite(epe))


def validate_prediction(traj, conf, cost, length, frame_count):
    from adaptive_point4d.inputs import fixed_windows
    if traj.shape != (frame_count, 32, 3) or conf.shape != (frame_count, 32):
        raise ValueError('Unexpected output shape')
    actual = [{k: c[k] for k in ('start', 'end', 'length')} for c in cost['encoder_calls']]
    if actual != fixed_windows(frame_count, length, 8):
        raise ValueError('Observed chunk schedule differs from declaration')


def load_cohort(path):
    cohort = json.loads(Path(path).read_text())
    clips = cohort['clips']
    if (cohort.get('kind') != 'five_scene_fixed_context_validation'
            or cohort.get('lengths') != list(LENGTHS) or len(clips) != 5
            or len({c['key'] for c in clips}) != 5
            or len({c['scene_family'] for c in clips}) != 5):
        raise ValueError('Require five unique frozen scene families and all six lengths')
    if any(not c['key'].replace('_', '').replace('-', '').isalnum() for c in clips):
        raise ValueError('Unsafe clip key')
    return cohort


def verify_inputs(cohort_path, clip):
    sys.path.insert(0, str(ROOT / 'src'))
    from adaptive_point4d.inputs import load_inputs
    from adaptive_point4d.contracts import GroundTruth
    cohort = load_cohort(cohort_path)
    selected = next(c for c in cohort['clips'] if c['key'] == clip)
    paths = {}
    for key in ('runner_manifest', 'ground_truth', 'input_bridge'):
        ref = selected[key]
        paths[key] = (cohort_path.parent / ref['path']).resolve()
        if sha(paths[key]) != ref['sha256']:
            raise ValueError(f'Frozen {key} hash mismatch')
    bridge = json.loads(paths['input_bridge'].read_text())
    if bridge['projection_status'] != 'passed' or bridge['pilot_family'] or bridge['diagnostic_only']:
        raise ValueError('New scene must pass corrected registration and exclude pilots')
    # Verify actual source bytes, as well as the processed input identities.
    rgb = Path(json.loads(paths['runner_manifest'].read_text())['input'])
    rgb = (paths['runner_manifest'].parent / rgb).resolve()
    for item in bridge['selected_rgb_files']:
        if sha(rgb / item['name']) != item['sha256']:
            raise ValueError('Frozen source RGB hash mismatch')
    images, uv, ids, frames, info = load_inputs(paths['runner_manifest'])
    gt = GroundTruth.from_dict(json.loads(paths['ground_truth'].read_text()))
    frame_count = cohort['frames_per_scene']
    if images.shape != (frame_count, 294, 518, 3) or uv.shape != (32, 2):
        raise ValueError('Frozen frame/point count or resolution differs')
    if (list(frames) != list(range(frame_count)) or gt.frame_ids != list(frames)
            or list(ids) != gt.query_ids):
        raise ValueError('Frozen GT/frame/query identities differ')
    for key in ('processed_images_sha256', 'query_uv_sha256', 'query_ids_sha256'):
        if info[key] != bridge[key]:
            raise ValueError(f'Frozen input mismatch: {key}')
    return images, uv, ids, frames, info, gt


def worker(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    record = {'status': 'started', 'kind': 'five_scene_fixed_context_validation',
              'clip': args.clip, 'length': args.length, 'overlap': 8,
              'outside_documented_training_range': args.length > 64,
              'repetitions': [], 'flops_measured': False,
              'started_utc': utc_now(), 'phase': 'imports', 'seed': 0,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'cpu_threads': os.environ.get('OMP_NUM_THREADS'),
              'concurrent_execution': 'Up to four independent GPU workers on one host',
              'script_sha256': sha(__file__), 'cohort_sha256': sha(args.cohort), 'python': platform.python_version()}
    write_json(out / 'run.json', record)
    torch = None
    try:
        import numpy as np
        import torch
        sys.path.insert(0, str(ROOT / 'src'))
        from adaptive_point4d.backbone import load_frozen, run_fixed
        from adaptive_point4d.metrics import score_prediction
        record['phase'] = 'input_verification'
        write_json(out / 'run.json', record)
        images, uv, ids, frames, info, gt = verify_inputs(args.cohort, args.clip)
        record['input'] = info
        record['ground_truth_sha256'] = next(c for c in load_cohort(args.cohort)['clips'] if c['key'] == args.clip)['ground_truth']['sha256']
        record['source_commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        record['source_dirty'] = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
        record['source_file_sha256'] = {
            name: sha(ROOT / name) for name in (
                'scripts/run_five_scene_sweep.py', 'scripts/prepare_scene_sweep.py', 'src/adaptive_point4d/backbone.py',
                'src/adaptive_point4d/inputs.py', 'src/adaptive_point4d/metrics.py',
                'src/adaptive_point4d/pointodyssey.py', 'src/adaptive_point4d/input_bridge.py',
                'src/adaptive_point4d/contracts.py', 'configs/upstream.json')}
        record['environment'] = subprocess.check_output(
            [sys.executable, '-m', 'pip', 'freeze'], text=True) if importlib.util.find_spec('pip') else subprocess.check_output(
            ['uv', 'pip', 'freeze', '--python', sys.executable], text=True)
        if torch.__version__ != '2.6.0+cu124' or torch.version.cuda != '12.4':
            raise ValueError('Require original Torch 2.6.0+cu124 environment')
        record['phase'] = 'checkpoint_verification'
        write_json(out / 'run.json', record)
        if sha(args.checkpoint) != CHECKPOINT_SHA256:
            raise ValueError('Checkpoint differs from original frozen pilot weights')
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        lock = json.loads((ROOT / 'configs/upstream.json').read_text())
        model, hardware = load_frozen(args.upstream_root, args.checkpoint, lock)
        record['hardware'] = hardware
        record['phase'] = 'warmup'
        write_json(out / 'run.json', record)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        # Do not retain warmup tensors: their lifetime changes measured memory.
        warmup_traj, warmup_conf, warmup_cost = run_fixed(model, images, uv, args.length, 8)
        validate_prediction(warmup_traj, warmup_conf, warmup_cost, args.length, len(frames))
        if not (np.isfinite(warmup_traj).all() and np.isfinite(warmup_conf).all()):
            raise ValueError('Nonfinite warmup prediction')
        del warmup_traj, warmup_conf
        record['warmup_costs'] = warmup_cost
        write_json(out / 'run.json', record)
        for repeat in range(3):
            record.update(phase='measurement', active_repeat=repeat)
            write_json(out / 'run.json', record)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            traj, conf, cost = run_fixed(model, images, uv, args.length, 8)
            np.savez_compressed(out / f'tracks-{repeat}.npz', traj=traj, conf=conf,
                                query_uv=uv, query_ids=ids, frame_ids=frames)
            validate_prediction(traj, conf, cost, args.length, len(frames))
            score = score_prediction(traj, list(map(int, frames)), gt, gt.frame_ids,
                                     query_ids=list(ids)).to_dict()
            row = {'repeat': repeat, 'costs': cost, 'score': score,
                   'all_finite': bool(np.isfinite(traj).all() and np.isfinite(conf).all())}
            record['repetitions'].append(row)
            write_json(out / 'run.json', record)
            del traj, conf
            if not valid_repetition(row):
                record['status'] = 'invalid_predictions'
                break
        if record['status'] == 'started':
            record['status'] = 'completed'
        if record['status'] == 'completed':
            record['summary'] = {
            'mean_epe': statistics.mean(x['score']['epe'] for x in record['repetitions']),
            'median_tracking_seconds': statistics.median(x['costs']['tracking_seconds'] for x in record['repetitions']),
            'max_peak_allocated_bytes': max(x['costs']['peak_cuda_allocated_bytes'] for x in record['repetitions']),
            'max_peak_reserved_bytes': max(x['costs']['peak_cuda_reserved_bytes'] for x in record['repetitions']),
            }
    except Exception as error:
        record.update(status='oom' if torch is not None and isinstance(error, torch.OutOfMemoryError) else 'failed',
                      error_type=type(error).__name__, error=str(error))
        if torch is not None and torch.cuda.is_initialized():
            record['failure_memory'] = {
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()}
        (out / 'traceback.txt').write_text(traceback.format_exc())
    record['finished_utc'] = utc_now()
    write_json(out / 'run.json', record)
    checksums(out)
    return 0 if record['status'] == 'completed' else 2


def finalize_worker(destination, job, status, **details):
    """Retain partial measurements even after a timeout or hard process exit."""
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'run.json'
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        if path.exists():
            (destination / 'run-invalid.json.txt').write_bytes(path.read_bytes())
        record = {**job, 'repetitions': []}
    record.update(status=status, finished_utc=utc_now(), **details)
    write_json(path, record)
    checksums(destination)


def comparison_report(out, results):
    """Compare only completed repeats on the same physical GPU and weights."""
    records = {}
    for row in results:
        if row['status'] == 'completed':
            records[row['clip'], row['length']] = json.loads(
                (out / row['directory'] / 'run.json').read_text())
    rows = []
    for row in results:
        item = dict(row)
        record = records.get((row['clip'], row['length']))
        control = records.get((row['clip'], 64))
        if record and 'summary' in record:
            item.update(record['summary'])
        if record and control and 'summary' in record and 'summary' in control:
            a, b = record['hardware'], control['hardware']
            identity = ('gpu_uuid', 'checkpoint_sha256', 'upstream_commit', 'torch_version', 'cuda_version')
            matched = bool(a.get('gpu_uuid')) and all(a.get(k) == b.get(k) for k in identity)
            item['matched_control'] = matched
            if matched:
                epe, base = record['summary']['mean_epe'], control['summary']['mean_epe']
                item['epe_difference_vs_64_m'] = epe - base
                item['epe_reduction_percent_vs_64'] = 100 * (base - epe) / base if base else None
                item['runtime_ratio_vs_64'] = record['summary']['median_tracking_seconds'] / control['summary']['median_tracking_seconds']
                item['lower_mean_epe_than_64'] = epe < base
        rows.append(item)
    return {'development_only': True, 'gpu_experiments_completed': len(records),
            'interpretation': 'Five validation scenes; descriptive fixed-context comparison, no held-out adaptive-policy claim.',
            'results': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--clips', nargs='+', help='Frozen scene subset assigned to this GPU')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true', help='Without this flag, write only a plan')
    p.add_argument('--max-seconds', type=int, default=5400, help='Inference/batch cap; external host deletion remains required')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--clip', help=argparse.SUPPRESS)
    p.add_argument('--length', type=int, choices=LENGTHS, help=argparse.SUPPRESS)
    p.add_argument('--upstream-root', type=Path, default=ROOT / 'third_party/Point4D')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/point4d_final.pt')
    args = p.parse_args()
    if args.worker:
        return worker(args)
    if args.max_seconds <= 0:
        p.error('--max-seconds must be positive')
    cohort = load_cohort(args.cohort)
    clips = args.clips or [c['key'] for c in cohort['clips']]
    if len(set(clips)) != len(clips) or not set(clips) <= {c['key'] for c in cohort['clips']}:
        p.error('Unknown or repeated assigned clip')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [{'clip': c, 'length': n} for n in LENGTHS for c in clips]
    plan = {'status': 'planned_not_executed', 'jobs': jobs, 'overlap': 8,
            'warmups_per_job': 1, 'measurements_per_job': 3,
            'measured_runs_if_all_fit': len(jobs) * 3, 'cohort_sha256': sha(args.cohort), 'frames_per_scene': cohort['frames_per_scene'], 'development_only': True,
            'purpose': 'Context extrapolation; no adaptive or held-out claim',
            'same_hardware_fixed64_reference': True,
            'oom_behavior': 'Retain failure; skip larger lengths for that clip',
            'host_shutdown': 'Not managed by this script; archive and delete host separately',
            'max_batch_seconds': args.max_seconds, 'results': []}
    write_json(args.output / 'sweep.json', plan)
    if not args.execute:
        print('Plan written; no GPU inference or instance creation performed.')
        return 0
    start = time.monotonic()
    plan.update(status='running', started_utc=utc_now())
    write_json(args.output / 'sweep.json', plan)
    blocked = set()
    for job in jobs:
        if job['clip'] in blocked:
            plan['results'].append({**job, 'status': 'skipped_after_failure'})
            write_json(args.output / 'sweep.json', plan)
            continue
        remaining = args.max_seconds - (time.monotonic() - start)
        if remaining < 300:
            plan['results'].append({**job, 'status': 'skipped_time_cap'})
            write_json(args.output / 'sweep.json', plan)
            continue
        destination = args.output / f"{job['clip']}-fixed{job['length']}"
        argv = [sys.executable, str(Path(__file__).resolve()), '--worker', '--clip', job['clip'],
                '--length', str(job['length']), '--cohort', str(args.cohort.resolve()),
                '--output', str(destination.resolve()), '--upstream-root', str(args.upstream_root.resolve()),
                '--checkpoint', str(args.checkpoint.resolve())]
        with (args.output / f"{destination.name}.log").open('x') as log:
            details = {}
            try:
                process = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=min(remaining, 1200), cwd=ROOT)
                try:
                    completed = json.loads((destination / 'run.json').read_text())
                    status = completed['status']
                except (OSError, ValueError, KeyError):
                    status = 'failed_before_record'
                details['worker_returncode'] = process.returncode
                if status == 'started':
                    status = 'worker_exit_failure'
                if process.returncode and status == 'completed':
                    status = 'worker_exit_failure'
            except subprocess.TimeoutExpired as error:
                status = 'timeout'
                details['timeout_seconds'] = error.timeout
            except OSError as error:
                status = 'worker_launch_failure'
                details['error'] = str(error)
        if status != 'completed':
            finalize_worker(destination, job, status, **details)
        plan['results'].append({**job, 'status': status, 'directory': destination.name})
        if status != 'completed':
            blocked.add(job['clip'])
        write_json(args.output / 'sweep.json', plan)
    plan['status'] = 'completed' if all(x['status'] == 'completed' for x in plan['results']) else 'partial_with_failures_or_skips'
    plan['finished_utc'] = utc_now()
    write_json(args.output / 'sweep.json', plan)
    write_json(args.output / 'comparison.json', comparison_report(args.output, plan['results']))
    checksums(args.output)
    print(json.dumps({'status': plan['status'], 'results': plan['results']}, indent=2))
    return 0 if plan['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
