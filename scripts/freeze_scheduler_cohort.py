#!/usr/bin/env python3
"""Freeze the requested 10/2 cohort only after CPU input checks; reserve test."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.collection_backup import digest
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.contracts import SequenceManifest
from adaptive_point4d.scheduler_labels import is_pilot
from adaptive_point4d.paired_runner import validate_execution_inputs
spec=importlib.util.spec_from_file_location('planner',Path(__file__).with_name('plan_scheduler_collection.py'))
planner=importlib.util.module_from_spec(spec);spec.loader.exec_module(planner)
RESERVED_TEST={'dancingroom1_3rd2':'dancingroom','seminar_g110_0315_ego1':'seminar_g110_0315','ani12_new_f':'animal12'}
REV='4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'


def freeze(data_root, output_root, allow_prepared_subset=False):
    root=Path(data_root).resolve();sequences=[];families={'train':[],'val':[]};receipt_hashes={}
    for split,count in [('train',10),('val',2)]:
        path=root/(split+'-progress.json');progress=json.loads(path.read_text())
        if ((not allow_prepared_subset and (progress['status']!='downloaded_pending_family_review' or len(progress['selected'])!=count)) or not 1<=len(progress['selected'])<=count
            or progress['revision']!=REV or progress.get('test_scores_read') is not False
            or progress.get('inference_run') is not False):
            raise ValueError('complete score-blind 10-train/2-val preparation required')
        receipt_hashes[split]=digest(path)
        for scene in progress['selected']:
            if scene['split']!=split or is_pilot(scene['sequence_id']) or is_pilot(scene['scene_family_id']):
                raise ValueError('invalid split or pilot family')
            if scene['scene_family_id'] in RESERVED_TEST.values():raise ValueError('reserved test family leaked')
            families[split].append(scene['scene_family_id']);sequences.append(scene)
    flat=families['train']+families['val']
    if len(set(flat))!=len(sequences) or len({s['sequence_id'] for s in sequences})!=len(sequences):
        raise ValueError('12 distinct scene families and sequence IDs required')
    jobs=[]
    for scene in sequences:
        m=SequenceManifest.from_dict(json.loads(Path(scene['sequence_manifest']).read_text()))
        if (m.example_origin=='synthetic_fixture' or m.frame_ids!=list(range(1000)) or len(m.queries)!=32 or list(m.lengths)!=[32,48,64,80,96,128]
            or m.sequence_id!=scene['sequence_id'] or m.scene_family_id!=scene['scene_family_id'] or m.split!=scene['split']):
            raise ValueError('cohort dimensions or identities differ from protocol')
        images,uv,ids,frames,info=load_inputs(scene['input_manifest'])
        bridge=info['spec']['input_bridge']
        if bridge['projection_status']!='passed' or bridge.get('diagnostic_only') is not False or bridge.get('pilot_family') is not False:raise ValueError('unverified calibration')
        if any(bridge.get(key)!=info[key] for key in ('processed_images_sha256','query_uv_sha256','query_ids_sha256')):
            raise ValueError('missing or changed prepared input hash')
        validate_execution_inputs(images,uv,ids,frames,m)
        for key in ('sequence_manifest','ground_truth'):
            if digest(scene[key])!=bridge[key+'_sha256']:raise ValueError('prepared contract changed')
        if frames.tolist()!=m.frame_ids or ids.tolist()!=[q.query_id for q in m.queries]:
            raise ValueError('actual query/frame identities differ')
        del images
        for prefix in range(2,21,2):
            jobs.append({key:scene[key] for key in ('input_manifest','sequence_manifest','ground_truth')} |
                        {'prefix_chunks':prefix,'output':str(Path(output_root)/m.sequence_id/f'b{prefix:02d}')})
    plan=planner.plan({'families':families,'jobs':jobs})
    if len(plan['jobs'])!=10*len(sequences) or plan['point4d_calls']!=920*len(sequences):raise ValueError('unexpected collection size')
    plan.update(cohort_complete=len(sequences)==12,prepared_subset=allow_prepared_subset,preparation_receipt_sha256=receipt_hashes,reserved_test_sequences=RESERVED_TEST,
                dataset_revision=REV,readiness='cpu_inputs_verified_pending_real_gpu_gate',measured=False,
                test_scores_read=False,independence_scope='Distinct canonical dataset scene families; assets may recur across scenes.')
    return plan


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-prepared-subset',action='store_true',help='Explicit staged collection while remaining inputs download')
    a=p.parse_args();result=freeze(a.data_root,a.output_root,a.allow_prepared_subset)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU_READY',len(result['jobs']),'boundaries',result['point4d_calls'],'Point4D calls, excluding real GPU gates')
