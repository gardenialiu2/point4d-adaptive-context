#!/usr/bin/env python3
"""Audit downloaded sweep artifacts without datasets, weights, or a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    root = Path(root)
    checked = 0
    for manifest in root.rglob('SHA256SUMS.json'):
        for name, expected in json.loads(manifest.read_text()).items():
            path = manifest.parent / name
            if path.parent != manifest.parent or sha(path) != expected:
                raise ValueError(f'Checksum mismatch: {path}')
            checked += 1
    sweep = json.loads((root / 'sweep.json').read_text())
    comparison = json.loads((root / 'comparison.json').read_text())
    rows = []
    for job in sweep['results']:
        if 'directory' not in job:
            rows.append(dict(job))
            continue
        folder = root / job['directory']
        record = json.loads((folder / 'run.json').read_text())
        if record['status'] != job['status']:
            raise ValueError('Job status differs from sweep')
        predictions = []
        for path in sorted(folder.glob('tracks-*.npz')):
            with np.load(path, allow_pickle=False) as arrays:
                assert arrays['traj'].shape == (200, 32, 3)
                assert arrays['conf'].shape == (200, 32)
                assert arrays['frame_ids'].tolist() == list(range(200))
                finite = bool(np.isfinite(arrays['traj']).all() and np.isfinite(arrays['conf']).all())
                predictions.append({'file': path.name, 'finite': finite, 'sha256': sha(path)})
        row = {**job, 'predictions': predictions}
        if record['status'] == 'completed':
            repetitions = record['repetitions']
            assert len(repetitions) == len(predictions) == 3
            assert all(p['finite'] for p in predictions)
            assert record['hardware']['frozen'] and record['hardware']['gpu_uuid']
            assert record['hardware']['checkpoint_sha256'] == 'dacdabdd8678da9f247f6ac51aefcd1771a94af4b677166a5683b6971c4950cb'
            assert all(r['all_finite'] and r['score']['n_missing_pred'] == 0 for r in repetitions)
            errors = [r['score']['epe'] for r in repetitions]
            runtimes = [r['costs']['tracking_seconds'] for r in repetitions]
            assert statistics.mean(errors) == record['summary']['mean_epe']
            assert statistics.median(runtimes) == record['summary']['median_tracking_seconds']
            compared = next(r for r in comparison['results'] if r['clip'] == job['clip'] and r['length'] == job['length'])
            assert compared['matched_control']
            row.update(epe_per_repeat=errors, tracking_seconds_per_repeat=runtimes,
                       gpu_uuid=record['hardware']['gpu_uuid'], summary=record['summary'])
        rows.append(row)
    return {'kind': 'downloaded_real_gpu_artifact_audit', 'checksum_files_verified': checked,
            'dataset_or_checkpoint_loaded_locally': False,
            'rescored_against_ground_truth': False,
            'note': 'Checks saved GPU scores, repeat summaries, provenance, prediction shapes/finiteness and hashes; does not rerun the scorer.',
            'results': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.root)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'checksum_files_verified': result['checksum_files_verified'],
                      'jobs': len(result['results'])}))
