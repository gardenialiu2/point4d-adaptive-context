#!/usr/bin/env python3
"""Recover only hashed training manifests/annotations; never inspect candidate errors."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptive_point4d.contracts import GroundTruth, SequenceManifest
from adaptive_point4d.redesign_cohorts import rank_frozen_queries, rank_key
from adaptive_point4d.mixed_history import declare_history, branch_calls


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True);p.add_argument('--backups',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=json.loads(a.index.read_text());original=[r for r in rows if r['cohort']=='train_original98']
    if len(original)!=98 or len({r['state_id'] for r in original})!=98: raise ValueError('original98 identity mismatch')
    a.output.mkdir(parents=True,exist_ok=False)
    exact=sorted([{k:r[k] for k in ('sequence_id','boundary_index','state_id','archive_sha256','run_sha256','ground_truth_sha256')}
                  for r in original],key=lambda r:(r['sequence_id'],r['boundary_index']))
    write(a.output/'original98_rows.json',{'selected_version':'original98','row_count':98,'index_sha256':sha(a.index),'rows':exact,
          'vivian_active_training_hashes_confirmed':False,'replacement100_not_substituted':True})
    ranked,failures=[],[]
    for name in sorted({r['sequence_id'] for r in original}):
        candidates=sorted([r for r in original if r['sequence_id']==name],key=lambda r:r['boundary_index'])
        row=next((r for r in candidates if (a.backups/r['archive_path']).is_file()),None)
        try:
            if row is None: raise FileNotFoundError('no local raw archive for '+name)
            archive=a.backups/row['archive_path']
            if sha(archive)!=row['archive_sha256']:raise ValueError('archive hash mismatch')
            with tarfile.open(archive) as t:
                raw=t.extractfile('inputs/ground_truth.json').read()
                if hashlib.sha256(raw).hexdigest()!=row['ground_truth_sha256']:raise ValueError('inner annotation hash mismatch')
                spec=SequenceManifest.from_dict(json.load(t.extractfile('inputs/sequence_manifest.json')))
                truth=GroundTruth.from_dict(json.loads(raw))
            score=rank_frozen_queries(spec,truth)
            score.update(archive_path=row['archive_path'],archive_sha256=row['archive_sha256'],
                         ground_truth_sha256=row['ground_truth_sha256'],scope='historical first1000 training inputs',
                         rgb_revalidated=False,backbone_exposure='official dataset training; independent scheduler split')
            folder=a.output/name;folder.mkdir()
            write(folder/'sequence_manifest.json',spec.to_dict())
            ranked.append(score)
        except Exception as e:
            failures.append({'sequence_id':name,'error':str(e),'error_type':type(e).__name__})
    ranked.sort(key=rank_key)
    # Relative within the existing training pool. This is never a fresh-test ranking.
    selected=([{'sequence_id':r['sequence_id'],'role':'relative_heavy_training'} for r in ranked[:2]]+
              [{'sequence_id':r['sequence_id'],'role':'relative_ordinary_training'} for r in list(reversed(ranked))[:2]]) if len(ranked)>=4 else []
    write(a.output/'training_ranking.json',{'ranking':ranked,'failures':failures,'selected':selected,
          'selection_rule':'top two and bottom two by frozen-query occlusion ranking; ties by canonical video ID',
          'tracking_scores_used':False,'collection_ready':False,'requires':'RGB restoration and live input revalidation; Vivian versioned contract'})
    declarations=[]
    for item in selected:
        spec=SequenceManifest.from_dict(json.loads((a.output/item['sequence_id']/'sequence_manifest.json').read_text()))
        for policy in ('fixed32','fixed64','seeded'):
            plan=declare_history(spec.sequence_id,len(spec.frame_ids),policy,source_offset=spec.frame_ids[0])
            plan['sequence_manifest_sha256']=sha(a.output/spec.sequence_id/'sequence_manifest.json')
            for job in plan['jobs']:
                job.update(sequence_id=spec.sequence_id,policy=policy,seed=plan['seed'],generator=plan['generator'],
                           sequence_manifest_sha256=plan['sequence_manifest_sha256'])
                write(a.output/(spec.sequence_id+'-'+policy+'-'+str(job['target'])+'-job.json'),job)
            write(a.output/(spec.sequence_id+'-'+policy+'.json'),plan);declarations.append(plan)
    jobs=[j for d in declarations for j in d['jobs']]
    counts={'boundaries':len(jobs),'candidate_calls':len(jobs)*6,
            'continuation_calls':sum(j['continuation_calls'] for j in jobs),
            'prefix_replay_calls':sum(j['prefix_replay_calls'] for j in jobs)}
    counts['total_model_calls']=sum(counts[k] for k in ('candidate_calls','continuation_calls','prefix_replay_calls'))
    write(a.output/'mixed_call_counts.json',{'counts':counts,'measured':False,'selected_training_videos':selected,
          'execution':'deterministic replay per boundary, no shared-prefix reuse discount',
          'source_annotation_failures':failures})
    controls=[]
    paired_mixed=[]
    for item in selected:
        name=item['sequence_id']
        occupied={r['prefix_end'] for r in original if r['sequence_id']==name}
        for count in range(3,100):
            end=47+40*(count-1)
            if end-7+128>1000:break
            if end in occupied:continue
            calls=branch_calls(end,1000)
            job={'sequence_id':name,'policy':'fixed48','prefix_lengths':[48]*count,'model_prefix_end':end,
                 'model_endpoint':999,'source_prefix_end':end,'source_all_new_start':end+1,
                 'candidate_calls':6,'continuation_calls':sum(len(v)-1 for v in calls.values()),
                 'prefix_replay_calls':count,'branch_calls':calls,
                 'sequence_manifest_sha256':sha(a.output/name/'sequence_manifest.json')}
            controls.append(job)
            write(a.output/(name+'-fixed48-'+str(end)+'-job.json'),job)
        n=sum(j['sequence_id']==name for j in controls)
        candidates=[j for d in declarations if d['sequence_id']==name for j in d['jobs']]
        # Outcome-blind hash order provides reproducible matched size per video.
        def key(j):return hashlib.sha256(json.dumps([name,j['policy'],j['target'],20261129]).encode()).hexdigest()
        paired_mixed.extend(sorted(candidates,key=key)[:n])
    write(a.output/'fixed48_control.json',{'requested':48,'eligible':len(controls),'shortfall':48-len(controls),
        'scope':'same four training videos, first1000; >=3 completed chunks; full128 fits',
        'deduplication':'exclude all historical fixed48 model boundaries for same sequence/query input',
        'jobs':controls,'paired_mixed_jobs':[{'sequence_id':j['sequence_id'],'policy':j['policy'],'target':j['target']} for j in paired_mixed],
        'paired_sampling_rule':'per video select N mixed jobs by SHA256([video,policy,target,20261129]) ascending; N eligible new fixed48 states',
        'state_id_verification_required_before_export':True,'tracking_scores_used':False})
    print(json.dumps({'ranked_training_videos':len(ranked),'selected':selected,'counts':counts,'failures':failures},indent=2))


if __name__=='__main__':main()
