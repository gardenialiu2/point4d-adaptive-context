#!/usr/bin/env python3
"""Release reproducible raw annotations only after validating retained contracts.

This never removes model input pixels, selected ground truth, or Point4D outputs.
Original full annotations remain recoverable from the pinned official dataset.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.collection_backup import atomic_json,digest


def release(data_root, splits=('train','val')):
    if not splits or not set(splits) <= {'train','val','test'}:
        raise ValueError('explicit known splits required')
    root=Path(data_root).resolve();audit=root/'annotation-cache-release-ledger.json'
    records=json.loads(audit.read_text()) if audit.exists() else []
    states=[]
    for split in splits:
        receipt=root/(split+'-progress.json')
        if not receipt.exists():continue
        progress=json.loads(receipt.read_text());states.append(progress['status'])
        for scene in progress['selected']:
            folder=Path(scene['path'])
            if folder.resolve()!=root/'selected'/split/scene['sequence_id'] or folder.is_symlink():
                raise ValueError('source cache outside declared task directory')
            source=folder/'anno.npz'
            if not source.exists():continue
            if source.is_symlink():raise ValueError('annotation symlink refused')
            spec=json.loads(Path(scene['input_manifest']).read_text());bridge=spec['input_bridge']
            if bridge['projection_status']!='passed':raise ValueError('unvalidated input')
            for key in ('ground_truth','sequence_manifest'):
                if digest(scene[key])!=bridge[key+'_sha256']:raise ValueError('retained contract changed')
            checksum=digest(source)
            if checksum!=scene['annotation_sha256'] or checksum!=bridge['annotation_sha256']:
                raise ValueError('source annotation changed')
            records.append({'sequence_id':scene['sequence_id'],'split':split,'path':str(source),
                'sha256':checksum,'bytes':source.stat().st_size,'dataset':progress['dataset'],
                'revision':progress['revision'],'retained_ground_truth':scene['ground_truth'],
                'recovery':'Re-download full annotation from pinned official dataset; selected GT and calibration contracts remain local.'})
            atomic_json(audit,records)
            source.unlink()
            print('RELEASED_RAW_ANNOTATION',scene['sequence_id'],flush=True)
    return len(states)==len(splits) and all(s=='downloaded_pending_family_review' for s in states)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    while True:
        done=release(a.data_root)
        if done or not a.watch:break
        time.sleep(10)
