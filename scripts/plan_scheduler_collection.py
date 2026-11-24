#!/usr/bin/env python3
"""Validate declared train/val jobs and print bounded commands without GPU use."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptive_point4d.scheduler_labels import validate_declaration, validate_scoring_annotations


def plan(declaration):
    manifests = validate_declaration(declaration)
    jobs = []
    for job, manifest in zip(declaration['jobs'], manifests):
        prefix = job['prefix_chunks']
        validate_scoring_annotations(manifest, job['ground_truth'], prefix)
        start = 40 * prefix
        count = len(manifest.frame_ids)
        if count <= start + max(manifest.lengths):
            raise ValueError('need later scoring frames after full 64 candidate')
        calls = prefix
        for length in manifest.lengths:
            end = start + length - 1
            calls += 1
            while end < count - 1:
                end = min(end + 40, count - 1)
                calls += 1
        frozen = dict(job)
        frozen['input_hashes'] = {key: hashlib.sha256(Path(job[key]).read_bytes()).hexdigest()
                                  for key in ('input_manifest', 'sequence_manifest', 'ground_truth')}
        jobs.append({**frozen, 'sequence_id': manifest.sequence_id, 'boundary_index': prefix, 'point4d_calls': calls,
                     'command': [sys.executable, 'scripts/collect_triples.py', '--manifest', job['input_manifest'],
                                 '--sequence-manifest', job['sequence_manifest'], '--prefix-chunks', str(prefix),
                                 '--scoring-start-frame', str(manifest.frame_ids[start + max(manifest.lengths)]), '--output', job['output']]})
    return {'families': declaration['families'], 'jobs': jobs, 'point4d_calls': sum(j['point4d_calls'] for j in jobs),
            'retries': 0, 'continuation_policy': 'fixed_48_overlap_8', 'executes_gpu': False}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--declaration', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = plan(json.loads(a.declaration.read_text()))
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
