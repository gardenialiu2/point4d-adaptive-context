#!/usr/bin/env python3
"""Freeze Vivian's exact20setting full-rollout grid; never fit or select a model."""
import argparse,json,os,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.policy_batch import freeze_study_from_bridges
from adaptive_point4d.measurement_provenance import build_effective_config,canonical_sha256,file_sha256
from adaptive_point4d.inputs import load_inputs
ROOT=Path(__file__).resolve().parents[1]

def prepare(full_progress,cohort_root,out,runs_root):
 out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);runs_root=Path(runs_root).resolve();cohort_root=Path(cohort_root).resolve()
 progress=json.loads(Path(full_progress).read_text())
 if progress['status']!='ready' or progress['split']!='val' or len(progress['prepared'])!=2:raise ValueError('two complete validation videos required')
 if any(x['diagnostic_only'] or x['projection_status']!='passed' for x in progress['prepared']):raise ValueError('diagnostic input forbidden in selection')
 bridges=[cohort_root/'data/prepared/animal8/inputs',cohort_root/'test-inputs/prepared/dancingroom1_3rd2/inputs']
 bridges += [Path(x['runner_manifest']).parent for x in progress['prepared']]
 study_path=out/'study.json';freeze_study_from_bridges(bridges,study_path)
 protocol=json.loads((ROOT/'configs/policy_measurement_protocol.json').read_text());configs=[];specs={}
 for f in sorted((ROOT/'scheduler-validation-grid').glob('*/policy.json')):
  config=json.loads(f.read_text());scheduler=ROOT/config['scheduler_path'];saved=json.loads(scheduler.read_text())
  if config['lambda_m_per_gib']!=saved['lambda_m_per_gib'] or saved['availability']!='previous_accepted':raise ValueError('policy/grid lambda or availability differs')
  ident=f.parent.name;specs[ident]={'policy':'learned_direct','policy_path':str(f)}
  effective=build_effective_config(ident,'learned_direct',config,protocol,'0.3')
  configs.append({'config_id':ident,'effective_config':effective,'config_sha256':canonical_sha256(effective)})
 if len(configs)!=20:raise ValueError('exact20setting archive required')
 ident='fixed_48';config_path=ROOT/'configs/policy_defaults.json';config=json.loads(config_path.read_text());effective=build_effective_config(ident,ident,config,protocol,'0.3')
 specs[ident]={'policy':ident,'policy_path':str(config_path)};configs.append({'config_id':ident,'effective_config':effective,'config_sha256':canonical_sha256(effective)})
 plan={'schema_version':1,'kind':'validation_artifact_plan_v1','study_manifest':{'path':str(study_path),'sha256':file_sha256(study_path)},'measurement_protocol':{'path':str(ROOT/'configs/policy_measurement_protocol.json'),'sha256':file_sha256(ROOT/'configs/policy_measurement_protocol.json')},'reference_config_id':'fixed_48','configs':configs}
 jobs=[]
 for scene in progress['prepared']:
  input_path=Path(scene['runner_manifest']);images,uv,ids,frames,info=load_inputs(input_path)
  if len(frames)!=scene['frame_count']:raise ValueError('full input length changed')
  del images
  for c in configs:
   name=c['config_id'];spec=specs[name]
   for repeat in range(3):
    folder=runs_root/scene['sequence_id']/name/f'repeat-{repeat}'
    argv=['scripts/run_policy.py','--manifest',str(input_path),'--sequence-manifest',scene['sequence_manifest'],'--policy',spec['policy'],'--policy-config',spec['policy_path'],'--measurement-protocol',plan['measurement_protocol']['path'],'--repeat-id',str(repeat),'--config-id',name,'--seed',str(protocol['repeat_seeds'][repeat]),'--output',str(folder)]
    jobs.append({'config_id':name,'sequence_id':scene['sequence_id'],'repeat_id':repeat,'run_dir':str(folder),'score_path':str(folder/'score.json'),'run_argv':argv,'score_argv':['scripts/evaluate.py','--result',str(folder/'chunk_result.json'),'--ground-truth',scene['ground_truth'],'--manifest',scene['sequence_manifest'],'--out',str(folder/'score.json'),'--require-costs'],'input_manifest':str(input_path),'sequence_manifest':scene['sequence_manifest'],'ground_truth':scene['ground_truth'],'input_hashes':{'input_manifest':file_sha256(input_path),'sequence_manifest':scene['hashes']['sequence_manifest'],'ground_truth':scene['hashes']['ground_truth']}})
 random.Random(2883).shuffle(jobs)
 for name,data in [('plan.json',plan),('jobs.json',{'jobs':jobs,'single_physical_gpu':True,'order_seed':2883,'validation_only':True}),('runs-index.json',{'schema_version':1,'kind':'policy_run_artifact_index_v1','runs':[{k:j[k] for k in ('config_id','sequence_id','repeat_id','run_dir','score_path')} for j in jobs]})]:
  (out/name).write_text(json.dumps(data,indent=2)+'\n')
 print('FROZEN',len(jobs),'measured rollouts plus',len(jobs)*protocol['warmup_runs'],'separate warmup rollouts',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full-progress',type=Path,required=True);p.add_argument('--cohort-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--runs-root',type=Path,required=True);a=p.parse_args();prepare(a.full_progress,a.cohort_root,a.out,a.runs_root)
