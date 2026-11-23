#!/usr/bin/env python3
"""Freeze five declared validation scenes before any context-sweep inference."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.pointodyssey import write_manifest_dir
from adaptive_point4d.input_bridge import prepare_rgb_inputs
from run_five_scene_sweep import LENGTHS, sha, write_json, load_cohort, verify_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True,
                   help='Pre-inference JSON: scenes [{key, source_sequence, scene_family}]')
    p.add_argument('--frames', type=int, required=True)
    p.add_argument('--reuse-prepared', type=Path, help='Reuse already verified per-scene folders; all hashes are rechecked before freeze')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    selection = json.loads(args.selection.read_text())
    scenes = selection['scenes']
    if (len(scenes) != 5 or len({s['key'] for s in scenes}) != 5
            or len({s['scene_family'] for s in scenes}) != 5 or args.frames < 200):
        raise ValueError('Require five distinct declared scenes and >=200 frames')
    args.output.mkdir(parents=True, exist_ok=False)
    cohort = {'kind': 'five_scene_fixed_context_validation', 'lengths': list(LENGTHS),
              'frames_per_scene': args.frames, 'queries': 32, 'resolution': [294, 518],
              'overlap': 8, 'seed': 0, 'warmups': 1, 'measurements': 3,
              'selection_sha256': sha(args.selection), 'clips': [],
              'point_selection': 'Initial-frame deterministic spatial sampling with explicit initial reprojection eligibility; no future motion ranking; not a single-object claim',
              'scope': 'Five validation scenes; no held-out or adaptive-policy claim'}
    def ref(path):
        return {'path': os.path.relpath(path.resolve(), args.output.resolve()), 'sha256': sha(path)}
    for scene in scenes:
        source = args.source / scene['source_sequence']
        prepared = args.output / scene['key']
        previous = args.reuse_prepared / scene['key'] if args.reuse_prepared else None
        if previous and (previous / 'inputs/input_bridge.json').is_file():
            prepared = previous
            imported, bridge = prepared / 'imported', prepared / 'inputs'
            receipt = json.loads((bridge / 'input_bridge.json').read_text())
            manifest = json.loads((imported / 'sequence_manifest.json').read_text())
            if (receipt['annotation_sha256'] != sha(source / 'anno.npz')
                    or receipt['ground_truth_sha256'] != sha(imported / 'ground_truth.json')
                    or receipt['sequence_manifest_sha256'] != sha(imported / 'sequence_manifest.json')
                    or receipt['runner_manifest_sha256'] != sha(bridge / 'runner_manifest.json')
                    or manifest['sequence_id'] != scene['key']
                    or manifest['scene_family_id'] != scene['scene_family']
                    or json.loads((imported / 'occlusion_note.json').read_text()).get('point_selection_strategy') != 'initial_spatial'):
                raise ValueError('Reused prepared scene identities differ')
        else:
            imported, bridge = prepared / 'imported', prepared / 'inputs'
            write_manifest_dir(source / 'anno.npz', imported, scene['key'], scene['scene_family'],
                               'val', max_frames=args.frames, max_points=32, lengths=(32, 48, 64),
                               source_coordinates='world', initial_rgb=source / 'rgbs/rgb_00000.jpg',
                               initial_projection_filter=True, point_selection_strategy='initial_spatial')
            prepare_rgb_inputs(imported, source / 'rgbs', source / 'anno.npz', bridge)
        gt = json.loads((imported / 'ground_truth.json').read_text())
        if len(gt['frame_ids']) != args.frames or len(gt['query_ids']) != 32:
            raise ValueError('Scene lacks the declared frames or 32 eligible points; do not silently replace')
        cohort['clips'].append({**scene, 'runner_manifest': ref(bridge / 'runner_manifest.json'),
                               'input_bridge': ref(bridge / 'input_bridge.json'),
                               'ground_truth': ref(imported / 'ground_truth.json'),
                               'sequence_manifest': ref(imported / 'sequence_manifest.json')})
    path = args.output / 'cohort.json'
    write_json(path, cohort)
    load_cohort(path)
    for scene in scenes:
        arrays = verify_inputs(path, scene['key'])
        del arrays
    write_json(args.output / 'freeze-receipt.json',
               {'status': 'all_five_inputs_verified_before_inference', 'cohort_sha256': sha(path)})
    print('Five-scene cohort frozen and verified:', sha(path), flush=True)


if __name__ == '__main__':
    main()
