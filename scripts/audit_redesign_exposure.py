#!/usr/bin/env python3
"""Join prior exposure records and cached inventories, without selecting by scores."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptive_point4d.redesign_cohorts import canonical_family


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--prior-more-log',type=Path,required=True)
    p.add_argument('--prior-occlusion-log',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    known=json.loads((ROOT/'results/cohort-prep-20261129/known_exposures.json').read_text())['records']
    records={r['sequence_id']:{'sequence_id':r['sequence_id'],'family':canonical_family(r['sequence_id']),
        'historical_roles':[r['status']],'evidence':[r['evidence']],
        'annotation_inspection':True,'tracking_or_evaluation_exposure':r['status'] not in ('input_rejected','reserved_and_diagnostic_inspected'),
        'exclude_from_fresh_test':True,'backbone_training_exposure':'unresolved_by_scheduler_record'} for r in known}
    def add(name,role,source,tracking=False,excluded=True):
        r=records.setdefault(name,{'sequence_id':name,'family':canonical_family(name),'historical_roles':[],
             'evidence':[],'annotation_inspection':True,'tracking_or_evaluation_exposure':False,
             'exclude_from_fresh_test':False,'backbone_training_exposure':'unresolved_by_scheduler_record'})
        r['historical_roles'].append(role);r['evidence'].append(source)
        r['tracking_or_evaluation_exposure'] |= tracking;r['exclude_from_fresh_test'] |= excluded
    sources=[]
    inventory=a.project_root/'point4d-integration-cost-aware/outputs/five-scene-lifecycle/verified-backup/outputs/five-scene-setup/inventory.json'
    cached=json.loads(inventory.read_text())
    sources.append({'path':str(inventory),'sha256':hashlib.sha256(inventory.read_bytes()).hexdigest()})
    for row in cached:
        name=Path(row['archive_prefix']).name
        add(name,'prior_annotation_inventory',str(inventory),excluded=False)
        records[name].update(rgb_count=row['rgb_count'],annotation_bytes=row['annotation_bytes'],dataset_split='val')
    progress=a.project_root/'point4d-integration-cost-aware/outputs/scheduler-restart-20261124/pre-deletion-progress.tar.gz'
    sources.append({'path':str(progress),'sha256':hashlib.sha256(progress.read_bytes()).hexdigest()})
    with tarfile.open(progress) as t:
        data=json.load(t.extractfile('home/ubuntu/scheduler-data/train-progress.json'))
    for r in data['rejected']:
        if r.get('scene'):add(r['scene'],'prior_preparation_rejected',str(progress))
    for log in (a.prior_more_log,a.prior_occlusion_log):
        s=log.read_text();source={'path':str(log),'sha256':hashlib.sha256(log.read_bytes()).hexdigest()};sources.append(source)
        names=set(re.findall(r'/prepared/([^/\s]+)/',s))|set(re.findall(r'/dataset/root/(?:train|val|test)/([^/\s]+)/',s))
        scored=set(re.findall(r'^SCORED ([A-Za-z0-9_]+)',s,re.M))
        names |= scored
        for name in sorted(names):add(name,'prior_tracking' if name in scored else 'prior_input_inspected',source,tracking=name in scored)
    excluded_families={r['family'] for r in records.values() if r['exclude_from_fresh_test']}
    for r in records.values():
        if r['family'] in excluded_families:r['exclude_from_fresh_test']=True
        r['freshness']='excluded_prior_family' if r['exclude_from_fresh_test'] else 'unverified; not automatically fresh'
    def write(name,obj):(a.output/name).write_text(json.dumps(obj,indent=2)+'\n')
    write('family_aliases.json',{'status':'conservative_aliases_metadata_review_pending','aliases':{r['sequence_id']:r['family'] for r in sorted(records.values(),key=lambda r:r['sequence_id'])},
          'rules':'animal/ani and robot/character/r aliases; camera suffix grouping; kg together; metadata may merge further'})
    write('candidate_inventory.json',{'status':'partial_inventory_not_frozen','dataset':'aharley/pointodyssey',
        'revision':'4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb','records':sorted(records.values(),key=lambda r:r['sequence_id']),
        'broader_dataset':'pinned archive identities in ../dataset-tree.json; full scene/annotation inventory absent locally'})
    write('exposure_audit.json',{'status':'expanded_prior_record_audit_incomplete_source_pool','sources':sources,
        'known_initial_sequences':len(known),'expanded_sequences':len(records),'excluded_families':sorted(excluded_families),
        'tracking_scores_used_for_selection':False,'annotation_only_distinguished':True,
        'remaining':'broader annotation/RGB scene metadata, full family review, audit remaining prior output manifests before freeze'})
    write('cohorts.json',{'status':'not_frozen','ordinary_test':[],'heavy_full_video_test':[],'new_validation':[],
        'requested':{'ordinary_test_families':5,'heavy_full_video_test_families':5,'validation_ordinary':3,'validation_heavy':2},
        'known_stress_regression':['girl_egocentric','scene1_0129_ego','scene_carb_h_tables_ego1','kg_ego1','kg_ego2'],
        'stress_family_note':'kg views share one conservative family; five clips are not five independent families',
        'reason':'broader annotations/RGB unavailable locally; no fresh cohort fabricated; prepare_redesign_inputs.py provides strict importer/bridge checks',
        'ranking':'32 identical frozen evaluation queries; descending median valid-hidden fraction then median longest valid hidden run then video ID',
        'query_selection':'existing importer, initial visible/valid/finite/in-bounds; stride1; no registration filter or weakened2px checks',
        'extent':{'ordinary_test':'first1000','heavy_test':'full','known_stress':'full'},
        'replacement_order':'freeze candidate list before imports; retain failures and never replace using tracking outcomes'})
    print(json.dumps({'expanded_sequences':len(records),'excluded_families':len(excluded_families),'fresh_cohorts_frozen':False}))


if __name__=='__main__':main()
