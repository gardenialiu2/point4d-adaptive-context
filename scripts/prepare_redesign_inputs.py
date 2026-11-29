#!/usr/bin/env python3
"""Prepare a predeclared annotation/RGB candidate list using strict existing checks.

Run on storage holding the source annotations/RGB. Failed imports are retained;
no new tracking scores are loaded and no cohort is silently frozen.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from adaptive_point4d.pointodyssey import write_manifest_dir
from adaptive_point4d.input_bridge import prepare_rgb_inputs
from adaptive_point4d.contracts import SequenceManifest, GroundTruth, SIX_WAY_LENGTHS
from adaptive_point4d.redesign_cohorts import rank_frozen_queries, rank_key, canonical_family


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); rows=json.loads(a.candidates.read_text())['candidates']
    a.output.mkdir(parents=True,exist_ok=False)
    ready,failed=[],[]
    for order,row in enumerate(rows):
        name=row['sequence_id']
        if Path(name).name != name or name in ('.','..'): raise ValueError('unsafe sequence id')
        folder=a.output/name
        try:
            if row['extent'] not in ('full','first1000'): raise ValueError('declare temporal extent')
            if sha(row['annotation']) != row['annotation_sha256']: raise ValueError('source annotation hash changed')
            write_manifest_dir(row['annotation'],folder/'imported',name,canonical_family(name),row['split'],
                max_frames=0 if row['extent']=='full' else 1000,max_points=32,lengths=SIX_WAY_LENGTHS,
                initial_rgb=Path(row['rgb_root'])/'rgb_00000.jpg',projection_tolerance_px=2.0,
                initial_registration_filter=False)
            note=json.loads((folder/'imported/occlusion_note.json').read_text())
            if note['projection_validation']['status']!='passed': raise ValueError('projection check unavailable')
            spec=SequenceManifest.from_dict(json.loads((folder/'imported/sequence_manifest.json').read_text()))
            truth=GroundTruth.from_dict(json.loads((folder/'imported/ground_truth.json').read_text()))
            if row['extent']=='first1000' and len(spec.frame_ids)!=1000: raise ValueError('fewer than 1000 frames')
            if len(spec.frame_ids)<168: raise ValueError('full longest candidate does not fit after initial chunk')
            rank=rank_frozen_queries(spec,truth)
            prepare_rgb_inputs(folder/'imported',row['rgb_root'],row['annotation'],folder/'inputs')
            rank.update(replacement_order=order,extent=row['extent'],split=row['split'],
                        source_annotation_sha256=row['annotation_sha256'],
                        prepared_hashes={str(f.relative_to(folder)):sha(f) for f in folder.rglob('*.json')})
            ready.append(rank)
        except Exception as e:
            failed.append({'sequence_id':name,'replacement_order':order,'error_type':type(e).__name__,'error':str(e)})
        (a.output/'preparation_receipt.json').write_text(json.dumps({'status':'not_frozen','candidates_sha256':sha(a.candidates),
            'ranked':sorted(ready,key=rank_key),'failures':failed,'tracking_scores_used':False},indent=2)+'\n')


if __name__=='__main__':main()
