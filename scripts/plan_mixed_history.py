#!/usr/bin/env python3
"""Freeze one annotation-free video/policy schedule and per-boundary replay jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.contracts import SequenceManifest
from adaptive_point4d.mixed_history import declare_history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence-manifest', type=Path, required=True)
    p.add_argument('--policy', choices=['fixed32', 'fixed64', 'seeded', 'fixed48'], required=True)
    p.add_argument('--seed', type=int, default=20261129)
    p.add_argument('--targets', nargs='+', type=int, default=[200, 400, 600, 800])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    raw = a.sequence_manifest.read_bytes()
    spec = SequenceManifest.from_dict(json.loads(raw))
    if spec.manifest_version != '0.3' or spec.sampling_stride != 1:
        raise ValueError('mixed history declaration requires explicit v0.3 stride1 input')
    if spec.split != 'train':
        raise ValueError('mixed histories are training-only')
    declared = declare_history(spec.sequence_id, len(spec.frame_ids), a.policy,
                               seed=a.seed, targets=a.targets, source_offset=spec.frame_ids[0])
    declared['sequence_manifest_sha256'] = hashlib.sha256(raw).hexdigest()
    a.output.mkdir(parents=True, exist_ok=False)
    for job in declared['jobs']:
        job.update(sequence_id=spec.sequence_id, policy=a.policy, seed=a.seed,
                   generator=declared['generator'], sequence_manifest_sha256=declared['sequence_manifest_sha256'])
        (a.output / f"target-{job['target']}.json").write_text(json.dumps(job, indent=2)+'\n')
    (a.output / 'declaration.json').write_text(json.dumps(declared, indent=2)+'\n')
    print(json.dumps({'jobs': len(declared['jobs']), 'candidate_calls': 6*len(declared['jobs']),
                      'total_replay_calls': sum(j['prefix_replay_calls']+6+j['continuation_calls'] for j in declared['jobs']),
                      'measured': False}, indent=2))


if __name__ == '__main__': main()
