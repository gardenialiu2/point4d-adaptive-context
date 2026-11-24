#!/usr/bin/env python3
"""Run the sealed validation grid, freeze choices, then test the primary choice.

Every rollout is backed up off-host before the next starts. No test score is
opened until the validation-only freeze receipt itself has been acknowledged.
"""
import argparse,hashlib,json,os,statistics,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.collection_backup import digest,atomic_json,publish_bundle,verify_bundle,wait_for_backup
from adaptive_point4d.cost_objective import select_validation_policy
from adaptive_point4d.validation_artifacts import export_validation_artifacts,_audit_journal
from adaptive_point4d.contracts import ChunkResult,GroundTruth
from adaptive_point4d.metrics import score_chunk_result
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def freeze_grid(canonical):
    audit=select_validation_policy(canonical)
    # User's supplied protocol: choose among the20learnedsettings; fixed48 is the
    # reference, not a trained setting. If none fit, report none without relaxing.
    summaries=audit['config_summaries'];reference=audit['reference_total_median_runtime_s'];chosen=[]
    for budget,ratio in [('primary',1.),('secondary_1_25',1.25),('secondary_1_50',1.5)]:
        eligible=[v for v in summaries.values() if v['policy_name']=='learned_direct' and v['feasible'] and v['total_median_runtime_s']<=ratio*reference]
        winner=min(eligible,key=lambda v:(v['mean_video_epe_m'],v['total_median_runtime_s'],v['config_id'])) if eligible else None
        chosen.append({'budget_id':budget,'runtime_ratio':ratio,'chosen_config_id':winner['config_id'] if winner else None,'chosen_config_sha256':winner['config_sha256'] if winner else None,'status':'frozen' if winner else 'no_eligible_learned_setting','eligible_config_ids':sorted(v['config_id'] for v in eligible)})
    return {'kind':'frozen_scheduler_validation_grid_v1','validation_only':True,'test_data_used':False,'training_performed':False,'selection_rule':'lowest mean video EPE among learned settings within total runtime budget; tie lower runtime then config ID','runtime_aggregation':'median per video then sum videos','quality_aggregation':'mean repeats per video then equal mean across videos','memory_role':'reporting_only','canonical_sha256':hashlib.sha256(json.dumps(canonical,sort_keys=True,allow_nan=False).encode()).hexdigest(),'reference_total_median_runtime_s':reference,'selections':chosen,'config_summaries':summaries}


def execute(jobs,receipts,spool,upstream,checkpoint,timeout):
    receipts=Path(receipts);receipts.mkdir(parents=True,exist_ok=True)
    for number,job in enumerate(jobs):
        folder=Path(job['run_dir']);note=receipts/f'job-{number:03d}.json';log=receipts/f'job-{number:03d}.log'
        for k in ('input_manifest','sequence_manifest','ground_truth'):
            if digest(job[k])!=job['input_hashes'][k]:raise ValueError('Frozen input changed:'+k)
        if note.exists():
            old=json.loads(note.read_text())
            if old.get('status')!='completed_audited_backup' or old['job']!=job:raise ValueError('Incomplete or different prior job; preserve and triage instead of silently retrying')
            verify_bundle(old['backup']['archive'],old['backup']['sha256']);wait_for_backup(old['backup'],spool,timeout);continue
        if folder.exists():raise FileExistsError('Unreceipted output: '+str(folder))
        record={'job':job,'status':'started','started_unix':time.time()};atomic_json(note,record)
        error=None
        try:
            with log.open('x') as f:
                subprocess.run([sys.executable,*job['run_argv'],'--upstream-root',str(upstream),'--checkpoint',str(checkpoint)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                subprocess.run([sys.executable,*job['score_argv']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
            run=json.loads((folder/'run.json').read_text())
            if run['status']!='completed' or not run['measurement_eligible'] or run['runner_dirty']:raise ValueError('Unmeasured, incomplete or dirty execution')
        except Exception as e:error=e;record.update(status='failed',error=str(e))
        finally:
            if folder.exists():
                backup=publish_bundle(folder,job,spool,rows=Path(job['score_path']),log=log);record['backup']=backup;atomic_json(note,record)
                record['backup_ack']=wait_for_backup(backup,spool,timeout)
            record['finished_unix']=time.time()
            if error is None:record['status']='completed_audited_backup'
            atomic_json(note,record)
        if error is not None:raise error
        print('ROLLOUT_BACKED_UP',number+1,len(jobs),job['sequence_id'],job['config_id'],job['repeat_id'],flush=True)


def test_jobs(progress,primary,plan,runs_root):
    # Only called after the off-host acknowledgement of the frozen receipt.
    data=json.loads(Path(progress).read_text())
    if data['status']!='ready' or data['split']!='test' or len(data['prepared'])!=3:raise ValueError('all three full original test inputs required')
    selected=primary['chosen_config_id'];configs={c['config_id']:c for c in plan['configs']};jobs=[]
    if not selected:raise ValueError('No learned setting meets primary validation budget; do not invent a test policy')
    for scene in data['prepared']:
        for name in [selected,'fixed_48']:
            effective=configs[name]['effective_config'];policy=effective['policy_name']
            config_path=ROOT/('configs/policy_defaults.json' if name=='fixed_48' else 'scheduler-validation-grid/'+name+'/policy.json')
            for repeat in range(3):
                folder=Path(runs_root)/scene['sequence_id']/name/f'repeat-{repeat}'
                jobs.append({'config_id':name,'sequence_id':scene['sequence_id'],'repeat_id':repeat,'run_dir':str(folder),'score_path':str(folder/'score.json'),'diagnostic_only':scene['diagnostic_only'],'run_argv':['scripts/run_policy.py','--manifest',scene['runner_manifest'],'--sequence-manifest',scene['sequence_manifest'],'--policy',policy,'--policy-config',str(config_path),'--measurement-protocol',plan['measurement_protocol']['path'],'--repeat-id',str(repeat),'--config-id',name,'--seed','0','--output',str(folder)],'score_argv':['scripts/evaluate.py','--result',str(folder/'chunk_result.json'),'--ground-truth',scene['ground_truth'],'--manifest',scene['sequence_manifest'],'--out',str(folder/'score.json'),'--require-costs'],'input_manifest':scene['runner_manifest'],'sequence_manifest':scene['sequence_manifest'],'ground_truth':scene['ground_truth'],'input_hashes':{'input_manifest':scene['hashes']['runner_manifest'],'sequence_manifest':scene['hashes']['sequence_manifest'],'ground_truth':scene['hashes']['ground_truth']}})
    return jobs


def summarize_test(jobs,freeze):
    table=[]
    for job in jobs:
        folder=Path(job['run_dir']);run=json.loads((folder/'run.json').read_text());result=ChunkResult.from_dict(json.loads((folder/'chunk_result.json').read_text()));gt=GroundTruth.from_dict(json.loads(Path(job['ground_truth']).read_text()));score=score_chunk_result(result,gt).to_dict()
        if json.loads(Path(job['score_path']).read_text())['score']!=score:raise ValueError('test score recomputation differs')
        with np.load(folder/'tracks.npz',allow_pickle=False) as raw:uv,ids,frames=raw['query_uv'],raw['query_ids'],raw['frame_ids']
        _audit_journal(folder,run['passes'],run['decisions'],run['costs'],uv,ids,frames,identity=run,result=result)
        table.append({'sequence_id':job['sequence_id'],'config_id':job['config_id'],'repeat_id':job['repeat_id'],'diagnostic_only':job['diagnostic_only'],'epe_m':score['epe'],'n_valid':score['n_valid'],'n_missing_pred':score['n_missing_pred'],'runtime_s':run['costs']['runtime_s'],'peak_cuda_allocated_bytes':run['costs']['peak_cuda_allocated_bytes'],'peak_cuda_reserved_bytes':run['costs']['peak_cuda_reserved_bytes'],'gpu_uuid':run['hardware']['gpu_uuid']})
    summaries=[]
    for name in sorted({r['config_id'] for r in table}):
        for diagnostic in [False,True]:
            scenes=sorted({r['sequence_id'] for r in table if r['config_id']==name and r['diagnostic_only']==diagnostic});per=[]
            for scene in scenes:
                group=[r for r in table if r['config_id']==name and r['sequence_id']==scene]
                if len(group)!=3:raise ValueError('missing test repeats')
                per.append({'sequence_id':scene,'mean_epe_m':statistics.mean(r['epe_m'] for r in group),'median_runtime_s':statistics.median(r['runtime_s'] for r in group),'n_valid':group[0]['n_valid']})
            summaries.append({'config_id':name,'diagnostic_only':diagnostic,'videos':per,'mean_video_epe_m':statistics.mean(r['mean_epe_m'] for r in per),'total_median_runtime_s':sum(r['median_runtime_s'] for r in per),'peak_allocated_bytes':max(r['peak_cuda_allocated_bytes'] for r in table if r['config_id']==name and r['diagnostic_only']==diagnostic)})
    for row in summaries:
        reference=next(r for r in summaries if r['config_id']=='fixed_48' and r['diagnostic_only']==row['diagnostic_only'])
        row['runtime_ratio_to_fixed48']=row['total_median_runtime_s']/reference['total_median_runtime_s'];row['exceeds_primary_runtime_budget']=row['runtime_ratio_to_fixed48']>1.
    return {'kind':'frozen_scheduler_test_results_v1','frozen_config_id':freeze['selections'][0]['chosen_config_id'],'validation_freeze_sha256':hashlib.sha256(json.dumps(freeze,sort_keys=True).encode()).hexdigest(),'test_used_for_selection':False,'policy_changed_after_test':False,'diagnostic_scene_not_in_primary_aggregate':True,'summaries':summaries,'records':table}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['frozen','test-progress','receipts','backup-spool','upstream-root','checkpoint','summary']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backup-timeout',type=float,default=1800);a=p.parse_args();a.summary.mkdir(parents=True,exist_ok=False)
    state=a.summary/'status.json';atomic_json(state,{'phase':'validation','test_scored':False})
    try:
        plan=json.loads((a.frozen/'plan.json').read_text());jobs=json.loads((a.frozen/'jobs.json').read_text())['jobs']
        execute(jobs,a.receipts/'validation',a.backup_spool,a.upstream_root,a.checkpoint,a.backup_timeout)
        export_validation_artifacts(a.frozen/'plan.json',a.frozen/'runs-index.json',a.summary/'canonical-validation.json')
        canonical=json.loads((a.summary/'canonical-validation.json').read_text())
        freeze=freeze_grid(canonical);atomic_json(a.summary/'frozen-settings.json',freeze)
        atomic_json(a.summary/'validation-table.json',{'rows':list(freeze['config_summaries'].values()),'reference_total_runtime_s':freeze['reference_total_median_runtime_s']})
        record=publish_bundle(a.summary,jobs[0],a.backup_spool);wait_for_backup(record,a.backup_spool,a.backup_timeout)
        atomic_json(state,{'phase':'frozen_before_test','freeze_backup':record,'test_scored':False})
        testing=test_jobs(a.test_progress,freeze['selections'][0],plan,a.summary.parent/'runs/test');atomic_json(a.summary/'test-jobs.json',{'jobs':testing})
        execute(testing,a.receipts/'test',a.backup_spool,a.upstream_root,a.checkpoint,a.backup_timeout)
        atomic_json(a.summary/'test-results.json',summarize_test(testing,freeze));atomic_json(state,{'phase':'completed','test_scored':True,'frozen_config_id':freeze['selections'][0]['chosen_config_id']})
        # Different directory gives an immutable second summary bundle.
        final=a.summary.with_name(a.summary.name+'-final');final.mkdir()
        for f in a.summary.iterdir():
            if f.is_file(): (final/f.name).write_bytes(f.read_bytes())
        record=publish_bundle(final,jobs[0],a.backup_spool);wait_for_backup(record,a.backup_spool,a.backup_timeout)
        print('EXPERIMENT_COMPLETED_AND_BACKED_UP',flush=True)
    except Exception as e:
        atomic_json(state,{'phase':'failed','error':str(e)});print('EXPERIMENT_STOPPED',str(e),flush=True);raise
if __name__=='__main__':main()
