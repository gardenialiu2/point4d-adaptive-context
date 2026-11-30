#!/usr/bin/env python3
"""Freeze Vivian's full supplied lambda menu plus shared fixed48/fixed64 refs."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptive_point4d.measurement_provenance import build_effective_config


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared-validation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parallel-by-video',action='store_true',
        help='Pin ani1_new_f to GPU0 and ani16_new_ to GPU1, retaining all references on the same GPU as each video')
    a=p.parse_args(argv)
    a.output=a.output.resolve()
    if not a.output.is_relative_to(ROOT):raise ValueError('output must be inside this isolated checkout')
    a.output.mkdir(parents=True,exist_ok=False)
    menu_path=ROOT/'results/vivian-redesign-2026-11-29-no-r0/rollout_menu.json'
    model_path=ROOT/'results/vivian-redesign-2026-11-29-no-r0/all_new_scheduler.json'
    menu=json.loads(menu_path.read_text());saved=json.loads(model_path.read_text())
    assert set(saved['models'])=={'linear','mlp','history_mlp','history_tree'}
    assert len(menu)==36 and all(x['scoring_target']=='all_new' for x in menu)
    configs=[]
    for i,row in enumerate(menu):
        if row['scheduler_file']!='results/vivian-redesign-2026-11-29-no-r0/all_new_scheduler.json':raise ValueError('unexpected model source')
        name=f"{row['model_name']}-{row['cost']}-{str(row['penalty']).replace('.','p')}"
        config={**row,'scheduler_path':row['scheduler_file'],'lengths':[32,48,64,80,96,128],
            'scheduler_sha256':sha(model_path),'validation_candidate':True,
            'low_confidence_threshold':.5,'lower_quantile':.25,'threshold_tuned':False,
            'startup_protocol':'four_fixed48_chunks_before_strict_six_feature_decisions-v1'}
        configs.append({'config_id':name,'policy':'learned_direct','model':row['model_name'],
                        'cost':row['cost'],'lambda':row['penalty'],'lambda_unit':row['penalty_unit'],'config':config})
    defaults=json.loads((ROOT/'configs/policy_defaults.json').read_text())
    for policy in ('fixed_48','fixed_64'):
        configs.append({'config_id':policy,'policy':policy,'model':policy,'cost':'none','lambda':None,
                        'lambda_unit':'not_applicable','config':{**defaults,'validation_candidate':True}})
    protocol_path=ROOT/'configs/policy_single_pass_screen.json'
    protocol=json.loads(protocol_path.read_text())
    videos=[]
    for name in ('ani1_new_f','ani16_new_'):
        src=a.prepared_validation/name
        folder=a.output/'inputs'/name
        payloads={}
        for src_rel,dst_name in [('imported/sequence_manifest.json','sequence_manifest.json'),
                                 ('imported/ground_truth.json','ground_truth.json'),
                                 ('inputs/runner_manifest.json','runner_manifest.json')]:
            raw=(src/src_rel).read_bytes();x=json.loads(raw)
            if dst_name=='runner_manifest.json':x['input']=f'../../../../dataset/val/{name}/rgbs'
            write(folder/dst_name,x);payloads[dst_name]={'sha256':sha(folder/dst_name),'original_sha256':hashlib.sha256(raw).hexdigest()}
        spec=json.loads((folder/'sequence_manifest.json').read_text())
        if spec['split']!='val' or spec['manifest_version']!='0.3' or len(spec['queries'])!=32:raise ValueError('validation identities differ')
        truth=json.loads((folder/'ground_truth.json').read_text())
        if truth['frame_ids']!=spec['frame_ids'] or truth['query_ids']!=[q['query_id'] for q in spec['queries']]:raise ValueError('frame/query pairing differs')
        videos.append({'sequence_id':name,'frame_count':len(spec['frame_ids']),'query_count':32,'artifacts':payloads})
    jobs=[]
    for c in configs:
        config_path=a.output/'policies'/(c['config_id']+'.json');write(config_path,c['config'])
        effective=build_effective_config(c['config_id'],c['policy'],c['config'],protocol,'0.3')
        write(a.output/'effective_configs'/(c['config_id']+'.json'),effective)
        for v in videos:
            for rep in range(len(protocol['repeat_seeds'])):
                name=v['sequence_id'];base=a.output/'inputs'/name
                output=Path('outputs/validation-lambda-sweep')/name/c['config_id']/f'repeat-{rep}'
                def rel(x):return str(x.relative_to(ROOT))
                args=['python3','scripts/run_policy.py','--manifest',rel(base/'runner_manifest.json'),
                    '--sequence-manifest',rel(base/'sequence_manifest.json'),'--policy',c['policy'],
                    '--policy-config',rel(config_path),'--measurement-protocol',rel(protocol_path),
                    '--repeat-id',str(rep),'--config-id',c['config_id'],'--output',str(output)]
                score=['python3','scripts/evaluate.py','--result',str(output/'chunk_result.json'),
                       '--manifest',rel(base/'sequence_manifest.json'),'--ground-truth',rel(base/'ground_truth.json'),
                       '--out',str(output/'score.json'),'--require-costs']
                jobs.append({'job_id':f"{name}/{c['config_id']}/repeat-{rep}",'sequence_id':name,'config_id':c['config_id'],
                    'repeat_id':rep,'policy':c['policy'],'output':str(output),'run_argv':args,'score_argv':score,
                    'command':shlex.join(args),'score_command':shlex.join(score)})
    # Outcome-independent order: collect matched references and a real timing
    # gate before spending the rest of the allocation on learned settings.
    jobs.sort(key=lambda job:(not job['policy'].startswith('fixed_'),job['config_id'],job['sequence_id'],job['repeat_id']))
    video_assignment={'ani1_new_f':0,'ani16_new_':1}
    if a.parallel_by_video:
        for job in jobs:job['gpu_index']=video_assignment[job['sequence_id']]
    declaration={'source_vivian_commit':'4648f9d21ee6f6e3c99c3bc98324efccc9b8273b',
        'models_sha256':sha(model_path),'menu_sha256':sha(menu_path),'model_fit':'88 training rows; r0 excluded by Vivian receipt',
        'videos':videos,'configs':[{k:v for k,v in c.items() if k!='config'} for c in configs],
        'jobs':jobs,'measured_runs':len(jobs),'warmup_runs':len(jobs)*protocol['warmup_runs'],
        'total_full_video_runs':len(jobs)*(1+protocol['warmup_runs']),
        'measurement_protocol':protocol,'measurement_protocol_sha256':sha(protocol_path),
        'timing_limitations':'One fresh process per configuration/video; no separate warmup; startup in the timed execution window is included; no repeat spread. Repeat shortlisted configurations with controlled warmup later.',
        'shared_baselines':'one fixed48/fixed64 job per video/repetition referenced across all sweeps',
        'human_selection_only':True,'automatic_runtime_cutoff':None,'fresh_test_scores_opened':False,
        'memory':'time-weighted allocated/reserved samples; per-pass allocator maximum peaks; loading/warmup excluded',
        'bootstrap':'four fixed48 chunks for strict learned policies; first48 then64 for fixed64; no missing-feature zero fill',
        'launch_status':'not_launched; host lifecycle checks and external spending authorization receipt required'}
    if a.parallel_by_video:
        declaration['parallel_execution']={
            'enabled':True,'gpu_count':2,'strategy':'one_video_per_gpu',
            'video_assignment':video_assignment,
            'max_active_jobs_per_gpu':1,
            'references':'Every setting and both fixed references for a video run on that same physical GPU; no additional reference runs',
            'timing_groups':'Compare settings within each video/GPU group; aggregate runtime is sum of video runtimes, not concurrent batch elapsed time',
            'shared_host_contention':'Two independent model processes run concurrently; preserve this declared concurrency for references and candidates'}
    write(a.output/'declaration.json',declaration)
    print(json.dumps({'configs':len(configs),'videos':len(videos),'measured_runs':len(jobs),'warmups':declaration['warmup_runs'],'GPU_runs':0},indent=2))


if __name__=='__main__':main()
