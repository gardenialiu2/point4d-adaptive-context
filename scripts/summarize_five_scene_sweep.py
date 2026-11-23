#!/usr/bin/env python3
"""Audit four GPU shards and summarize the complete five-scene comparison."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from run_five_scene_sweep import LENGTHS, CHECKPOINT_SHA256, sha, write_json, valid_repetition


def summarize(root):
    root = Path(root)
    checked = 0
    jobs = []
    records = {}
    assignments = {}
    cohort_hashes = set()
    provenance = set()
    for shard in sorted(root.glob('gpu[0-3]')):
        plan = json.loads((shard / 'sweep.json').read_text())
        if plan['status'] in ('running', 'planned_not_executed'):
            raise ValueError('Shard is unfinished')
        if not (shard / 'SHA256SUMS.json').is_file():
            raise ValueError('Missing finalized shard checksums')
        cohort_hashes.add(plan['cohort_sha256'])
        for manifest in shard.rglob('SHA256SUMS.json'):
            for name, expected in json.loads(manifest.read_text()).items():
                path = manifest.parent / name
                if path.parent != manifest.parent or sha(path) != expected:
                    raise ValueError(f'Checksum mismatch: {path}')
                checked += 1
        for job in plan['results']:
            key = (job['clip'], job['length'])
            if key in records or any((x['clip'],x['length']) == key for x in jobs):
                raise ValueError('Duplicate setting')
            row = {**job, 'shard': shard.name}
            if 'directory' in job:
                folder = shard / job['directory']
                if not (folder / 'SHA256SUMS.json').is_file():
                    raise ValueError('Missing finalized worker checksums')
                record = json.loads((folder / 'run.json').read_text())
                assert record['status'] == job['status']
                if job['status'] == 'completed':
                    assert len(record['repetitions']) == 3
                    assert all(valid_repetition(x) for x in record['repetitions'])
                    assert record['cohort_sha256'] == plan['cohort_sha256']
                    for i, repeat in enumerate(record['repetitions']):
                        with np.load(folder / f'tracks-{i}.npz', allow_pickle=False) as arrays:
                            assert arrays['traj'].shape == (plan['frames_per_scene'],32,3)
                            assert arrays['conf'].shape == (plan['frames_per_scene'],32)
                            assert np.isfinite(arrays['traj']).all() and np.isfinite(arrays['conf']).all()
                            assert arrays['frame_ids'].tolist() == list(range(plan['frames_per_scene']))
                        assert repeat['repeat'] == i
                    assert statistics.mean(x['score']['epe'] for x in record['repetitions']) == record['summary']['mean_epe']
                    assert statistics.median(x['costs']['tracking_seconds'] for x in record['repetitions']) == record['summary']['median_tracking_seconds']
                    hardware = record['hardware']
                    assert hardware['frozen'] and hardware['gpu_uuid']
                    assert hardware['checkpoint_sha256'] == CHECKPOINT_SHA256
                    assert record['seed'] == 0
                    identity = {k:hardware[k] for k in ('checkpoint_sha256','upstream_commit','torch_version','cuda_version')}
                    identity['source_file_sha256'] = record['source_file_sha256']
                    provenance.add(json.dumps(identity,sort_keys=True))
                    gpu = assignments.setdefault(job['clip'], hardware['gpu_uuid'])
                    assert gpu == hardware['gpu_uuid'], 'One scene moved between GPUs'
                    row.update(record['summary'], gpu_uuid=gpu,
                        epe_per_repeat=[x['score']['epe'] for x in record['repetitions']],
                        tracking_seconds_per_repeat=[x['costs']['tracking_seconds'] for x in record['repetitions']])
                    records[key] = record
            jobs.append(row)
    assert len(cohort_hashes) == 1 and len(provenance) <= 1
    scenes = sorted({x['clip'] for x in jobs})
    assert len(scenes) == 5 and len(jobs) == 30
    assert {(x['clip'],x['length']) for x in jobs} == {(s,n) for s in scenes for n in LENGTHS}
    for row in jobs:
        if row['status'] != 'completed': continue
        for length in (48,64):
            control = records.get((row['clip'],length))
            if control:
                base = control['summary']
                row[f'epe_reduction_percent_vs_{length}'] = 100*(base['mean_epe']-row['mean_epe'])/base['mean_epe'] if base['mean_epe'] else None
                row[f'runtime_ratio_vs_{length}'] = row['median_tracking_seconds']/base['median_tracking_seconds']
    aggregates = []
    for length in LENGTHS:
        rows = [r for r in jobs if r['length'] == length and r['status'] == 'completed']
        aggregate = {'length':length,'completed_scenes':len(rows),'complete_five_scene_cohort':len(rows)==5}
        if len(rows)==5:
            aggregate.update(mean_scene_epe=statistics.mean(r['mean_epe'] for r in rows),
                sum_scene_median_tracking_seconds=sum(r['median_tracking_seconds'] for r in rows),
                max_peak_allocated_bytes=max(r['max_peak_allocated_bytes'] for r in rows),
                max_peak_reserved_bytes=max(r['max_peak_reserved_bytes'] for r in rows))
        aggregates.append(aggregate)
    for row in aggregates:
        if not row['complete_five_scene_cohort']: continue
        for length in (48,64):
            base=next(r for r in aggregates if r['length']==length)
            if base['complete_five_scene_cohort']:
                row[f'epe_reduction_percent_vs_{length}']=100*(base['mean_scene_epe']-row['mean_scene_epe'])/base['mean_scene_epe'] if base['mean_scene_epe'] else None
                row[f'runtime_ratio_vs_{length}']=row['sum_scene_median_tracking_seconds']/base['sum_scene_median_tracking_seconds']
    return {'kind':'real_gpu_five_scene_validation_comparison','cohort_sha256':next(iter(cohort_hashes)),
        'checksum_files_verified':checked, 'completed_jobs':len(records), 'measured_repetitions':len(records)*3,
        'all_30_settings_completed':len(records)==30,'scene_gpu_assignments':assignments,
        'dataset_or_weights_loaded_by_audit':False,'rescored_locally':False,
        'timing_scope':'upstream tracking with synchronization; up to four concurrent GPU workers on a shared host; three workers finish earlier; loading/warmup/export excluded',
        'interpretation':'Five validation scenes, equal scene weights; no held-out or adaptive-policy claim',
        'aggregates':aggregates,'results':jobs}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    result=summarize(args.root);write_json(args.output,result)
    print(json.dumps({'completed_jobs':result['completed_jobs'],'measured_repetitions':result['measured_repetitions']}))
