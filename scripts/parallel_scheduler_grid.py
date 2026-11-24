#!/usr/bin/env python3
"""Parallel controller with per-device matched fixed48 references.

The measured runner remains at afbd567. This administrative controller runs
outside its clean checkout, leaving its source/config signatures unchanged.
"""
import argparse,copy,hashlib,importlib.util,json,math,statistics,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parent if (Path(__file__).resolve().parent/'src').exists() else Path(__file__).resolve().parents[1]
# On GPU nodes this script sits next to repo/, not in the measured checkout.
if not (REPO/'src').exists():REPO=Path('/home/ubuntu/validation-task/repo')
sys.path.insert(0,str(REPO/'src'))
from adaptive_point4d.collection_backup import atomic_json,digest,publish_bundle,verify_bundle,wait_for_backup
from adaptive_point4d.validation_artifacts import export_validation_artifacts
from adaptive_point4d.cost_objective import select_validation_policy
spec=importlib.util.spec_from_file_location('sealed_driver',REPO/'scripts/run_scheduler_validation_grid.py');driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


def partition(configs,counts,n=4):
    """Balance remaining work by completion counts only; no quality scores."""
    names=sorted((c['config_id'] for c in configs if c['config_id']!='fixed_48'),key=lambda x:(-counts.get(x,0),x))
    if len(names)!=20 or n!=4:raise ValueError('exact20setting four-device grid required')
    choices=[]
    for k in range(1,21):
        sizes=[k]+[(20-k+i)//3 for i in (2,1,0)]
        loads=[6*(k+1)-sum(counts.get(x,0) for x in names[:k])-counts.get('fixed_48',0)]+[6*(s+1) for s in sizes[1:]]
        choices.append((max(loads),sum(loads),k))
    k=min(choices)[2];groups=[names[:k],[],[],[]]
    for i,name in enumerate(names[k:]):groups[1+i%3].append(name)
    return groups


def aggregate(canonicals,global_plan):
    """Select by EPE subject to each setting's own matched-device runtime budget."""
    expected={c['config_id']:c for c in global_plan['configs'] if c['config_id']!='fixed_48'}
    summaries={};refs=[];source=None;cohort=None;hardware_class=None
    for canonical in canonicals:
        audited=select_validation_policy(canonical);hw={k:v for k,v in canonical['hardware'].items() if k!='gpu_uuid'}
        if source is None:source=canonical['execution_provenance'];cohort=canonical['cohort'];hardware_class=hw
        if canonical['execution_provenance']!=source or canonical['cohort']!=cohort or hw!=hardware_class:raise ValueError('Parallel shards must share source, inputs, scoring, model checkpoint and GPU class')
        ref=audited['reference_total_median_runtime_s'];refs.append({'gpu_uuid':canonical['hardware']['gpu_uuid'],'total_median_runtime_s':ref,'reference':audited['config_summaries']['fixed_48'],'canonical_sha256':hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest()})
        for name,row in audited['config_summaries'].items():
            if name=='fixed_48':continue
            if name not in expected or name in summaries or row['config_sha256']!=expected[name]['config_sha256']:raise ValueError('Duplicate, missing or changed parallel candidate')
            summaries[name]={**row,'gpu_uuid':canonical['hardware']['gpu_uuid'],'matched_fixed48_total_median_runtime_s':ref,'runtime_ratio_to_matched_fixed48':row['total_median_runtime_s']/ref if row['feasible'] else None}
    if set(summaries)!=set(expected):raise ValueError('All20settings must be present exactly once')
    selections=[]
    for ident,ratio in [('primary',1.),('secondary_1_25',1.25),('secondary_1_50',1.5)]:
        eligible=[v for v in summaries.values() if v['feasible'] and v['runtime_ratio_to_matched_fixed48']<=ratio]
        winner=min(eligible,key=lambda v:(v['mean_video_epe_m'],v['runtime_ratio_to_matched_fixed48'],v['config_id'])) if eligible else None
        selections.append({'budget_id':ident,'runtime_ratio':ratio,'chosen_config_id':winner['config_id'] if winner else None,'chosen_config_sha256':winner['config_sha256'] if winner else None,'status':'frozen' if winner else 'no_eligible_learned_setting','eligible_config_ids':sorted(v['config_id'] for v in eligible)})
    return {'kind':'parallel_frozen_scheduler_grid_v1','validation_only':True,'test_data_used':False,'training_performed':False,'created_unix':time.time(),'measurement_amendment':'four physical GPUs; each setting and all its validation repeats/videos share the same physical GPU with its matched fixed48 reference. Runtime ratios use that matched reference.','quality_aggregation':'mean repeats per video then equal mean across videos','memory_role':'reporting_only','selection_rule':'lowest mean validation EPE among learned settings within matched runtime budget; tie lower matched ratio then config ID','execution_provenance':source,'hardware_class':hardware_class,'references':refs,'selections':selections,'config_summaries':summaries}


def execute_with_backup_recovery(jobs,receipts,spool,upstream,checkpoint,status):
    """Resume completed inference after acknowledgement delays, never rerun it."""
    while True:
        try:
            driver.execute(jobs,receipts,spool,upstream,checkpoint,1800)
            return
        except TimeoutError:
            pending=[]
            for p in Path(receipts).glob('job-*.json'):
                note=json.loads(p.read_text())
                if note['status']=='completed_audited_backup':continue
                folder=Path(note['job']['run_dir'])
                run=json.loads((folder/'run.json').read_text())
                if run['status']!='completed' or not run.get('measurement_eligible') or not Path(note['job']['score_path']).is_file() or 'backup' not in note:
                    raise ValueError('Incomplete inference cannot be recovered as a completed measurement')
                verify_bundle(note['backup']['archive'],note['backup']['sha256']);pending.append((p,note))
            if not pending:raise
            atomic_json(status,{'phase':'waiting_for_backup','pending_completed_runs':len(pending),'inference_rerun':False})
            for p,note in pending:
                while True:
                    try:
                        ack=wait_for_backup(note['backup'],spool,60)
                        break
                    except TimeoutError:print('WAITING_FOR_VERIFIED_OFFHOST_BACKUP',note['backup']['job_id'],flush=True)
                note.update(status='completed_audited_backup',backup_ack=ack,recovery_note='Backup acknowledgement delay; completed inference and score were preserved.')
                atomic_json(p,note)
            atomic_json(status,{'phase':'validation' if Path(status).parent.name.startswith('shard-') else 'test','recovered_without_inference_rerun':True})


def worker(shard,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);b=Path('/home/ubuntu/validation-task');plan=json.loads((Path(shard)/'plan.json').read_text());jobs=json.loads((Path(shard)/'jobs.json').read_text())['jobs'];receipts=root/'receipts';receipts.mkdir(exist_ok=True)
    # Reuse only actual completed source-identical jobs from this same GPU.
    old={}
    for p in (b/'receipts/validation').glob('job-*.json'):
        note=json.loads(p.read_text())
        if note['status']=='completed_audited_backup':old[note['job']['run_dir']]=(p,note)
    for i,job in enumerate(jobs):
        if Path(job['run_dir']).exists() and not (receipts/f'job-{i:03d}.json').exists():
            if job['run_dir'] not in old:raise ValueError('Existing incomplete run cannot be silently reused')
            source,note=old[job['run_dir']]
            if note['job']!=job:raise ValueError('Reused job differs from original frozen job')
            run=json.loads((Path(job['run_dir'])/'run.json').read_text())
            if run['runner_commit']!='afbd567597c5eca3eb9d18687cce925da9b10a58':raise ValueError('Reused source changed')
            atomic_json(receipts/f'job-{i:03d}.json',{**note,'reused_from_receipt':str(source)})
    status=root/'status.json';atomic_json(status,{'phase':'validation','test_scored':False})
    try:
        execute_with_backup_recovery(jobs,receipts,b/'backup-spool',b/'upstream',b/'checkpoints/point4d_final.pt',status)
        summary=root/'summary';summary.mkdir()
        export_validation_artifacts(Path(shard)/'plan.json',Path(shard)/'runs-index.json',summary/'canonical-validation.json')
        atomic_json(summary/'controller.json',{'sha256':digest(__file__),'shard':str(shard),'measured_source_revision':'afbd567597c5eca3eb9d18687cce925da9b10a58'})
        backup=publish_bundle(summary,jobs[0],b/'backup-spool');ack=wait_for_backup(backup,b/'backup-spool',1800)
        atomic_json(status,{'phase':'validation_complete_backed_up','backup':backup,'backup_ack':ack,'test_scored':False})
    except Exception as e:atomic_json(status,{'phase':'failed','error':str(e)});raise


def test_worker(progress,freeze_path,plan_path,scene,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);b=Path('/home/ubuntu/validation-task');freeze=json.loads(Path(freeze_path).read_text());plan=json.loads(Path(plan_path).read_text());jobs=[j for j in driver.test_jobs(progress,freeze['selections'][0],plan,b/'runs/test') if j['sequence_id']==scene]
    if len(jobs)!=6:raise ValueError('Each test device must run exactly one scene, frozen primary and fixed48, with3repeats')
    status=root/'status.json';atomic_json(status,{'phase':'test','freeze_sha256':digest(freeze_path)})
    try:
        execute_with_backup_recovery(jobs,root/'receipts',b/'backup-spool',b/'upstream',b/'checkpoints/point4d_final.pt',status)
        # Per-scene summary; aggregation across scenes is done after all are saved.
        records=[]
        for job in jobs:
            folder=Path(job['run_dir']);run=json.loads((folder/'run.json').read_text());result=driver.ChunkResult.from_dict(json.loads((folder/'chunk_result.json').read_text()));gt=driver.GroundTruth.from_dict(json.loads(Path(job['ground_truth']).read_text()));score=driver.score_chunk_result(result,gt).to_dict()
            if json.loads(Path(job['score_path']).read_text())['score']!=score:raise ValueError('test score differs on recomputation')
            with driver.np.load(folder/'tracks.npz') as raw:uv,ids,frames=raw['query_uv'],raw['query_ids'],raw['frame_ids']
            driver._audit_journal(folder,run['passes'],run['decisions'],run['costs'],uv,ids,frames,identity=run,result=result)
            records.append({'sequence_id':scene,'config_id':job['config_id'],'repeat_id':job['repeat_id'],'diagnostic_only':job['diagnostic_only'],'epe_m':score['epe'],'n_valid':score['n_valid'],'n_missing_pred':score['n_missing_pred'],'runtime_s':run['costs']['runtime_s'],'peak_cuda_allocated_bytes':run['costs']['peak_cuda_allocated_bytes'],'peak_cuda_reserved_bytes':run['costs']['peak_cuda_reserved_bytes'],'gpu_uuid':run['hardware']['gpu_uuid']})
        summary=root/'summary';summary.mkdir();atomic_json(summary/'test-results.json',{'freeze_sha256':digest(freeze_path),'frozen_config_id':freeze['selections'][0]['chosen_config_id'],'test_used_for_selection':False,'policy_changed_after_test':False,'records':records})
        backup=publish_bundle(summary,jobs[0],b/'backup-spool');ack=wait_for_backup(backup,b/'backup-spool',1800);atomic_json(status,{'phase':'test_complete_backed_up','backup':backup,'backup_ack':ack})
    except Exception as e:atomic_json(status,{'phase':'failed','error':str(e)});raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    w=sub.add_parser('worker');w.add_argument('--shard',type=Path,required=True);w.add_argument('--root',type=Path,required=True)
    t=sub.add_parser('test-worker');
    for k in ['progress','freeze','plan','scene','root']:t.add_argument('--'+k,required=True)
    a=p.parse_args()
    if a.mode=='worker':worker(a.shard,a.root)
    else:test_worker(a.progress,a.freeze,a.plan,a.scene,a.root)
