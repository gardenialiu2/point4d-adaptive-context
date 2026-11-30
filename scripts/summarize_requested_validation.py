#!/usr/bin/env python3
"""Report all requested sweep outcomes without selecting or rejecting by runtime."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptive_point4d.requested_validation_audit import audit_requested_job


def summarize(records):
    times=[r['runtime_s'] for r in records]
    duration=sum(r['memory_duration_s'] for r in records)
    return {'epe_m':statistics.mean(r['epe_m'] for r in records),
        'runtime_median_s':statistics.median(times),'runtime_min_s':min(times),'runtime_max_s':max(times),
        'average_allocated_gib':sum(r['average_allocated_bytes']*r['memory_duration_s'] for r in records)/duration/2**30,
        'average_reserved_gib':sum(r['average_reserved_bytes']*r['memory_duration_s'] for r in records)/duration/2**30,
        'peak_allocated_gib':max(r['peak_allocated_bytes'] for r in records)/2**30,
        'peak_reserved_gib':max(r['peak_reserved_bytes'] for r in records)/2**30,'repetitions':len(records)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--declaration',type=Path,required=True)
    p.add_argument('--outputs',type=Path,required=True);a=p.parse_args(argv);decl=json.loads(a.declaration.read_text())
    records={};failures=[];identities=set();audits=[];audit_cache={}
    for job in decl['jobs']:
        folder=ROOT/job['output']
        try:
            run=json.loads((folder/'run.json').read_text());score=json.loads((folder/'score.json').read_text())
            if run.get('status')!='completed' or run.get('measurement_eligible') is not True or score.get('measured_costs') is not True:
                raise ValueError('run is not a comparable measured completion')
            receipt=audit_requested_job(ROOT,a.declaration,decl,job,folder,run,score,audit_cache)
            s=score['score'];cost=run['costs'];mem=run['memory_sampling']
            if s['n_missing_pred']!=0 or s['epe'] is None:raise ValueError('incomplete scoring coverage')
            r={'epe_m':s['epe'],'runtime_s':cost['runtime_s'],'memory_duration_s':mem['duration_seconds'],
               'average_allocated_bytes':mem['time_average_allocated_bytes'],
               'average_reserved_bytes':mem['time_average_reserved_bytes'],
               'peak_allocated_bytes':cost['peak_cuda_allocated_bytes'],
               'peak_reserved_bytes':cost['peak_cuda_reserved_bytes']}
            if any(not math.isfinite(v) or v<0 for v in r.values()) or r['memory_duration_s']<=0:
                raise ValueError('invalid measured value')
            source=run['source_provenance'];hardware=run['hardware']
            identities.add((hardware['gpu_uuid'],source['source_revision'],source['callback_signature'],
                            json.dumps(hardware,sort_keys=True)))
            records.setdefault((job['config_id'],job['sequence_id']),[]).append(r)
            audits.append(receipt)
        except (OSError,KeyError,ValueError,TypeError) as e:
            failures.append({'job_id':job['job_id'],'reason':str(e),'directory':str(folder)})
    if len(identities)>1:raise ValueError('mixed physical GPU/source/callback identities; do not pool these timings')
    per_video=[];by_config={}
    for config in decl['configs']:
        complete=[]
        for video in decl['videos']:
            name=video['sequence_id'];rows=records.get((config['config_id'],name),[])
            expected=sum(j['config_id']==config['config_id'] and j['sequence_id']==name for j in decl['jobs'])
            if not expected or len(rows)!=expected:continue
            row={'config_id':config['config_id'],'sequence_id':name,**summarize(rows)}
            per_video.append(row);complete.append(row)
        if len(complete)==len(decl['videos']):
            all_rows=[r for video in decl['videos'] for r in records[(config['config_id'],video['sequence_id'])]]
            by_config[config['config_id']]={**summarize(all_rows),
                'repetitions':len(all_rows)//len(decl['videos']),
                'measured_video_runs':len(all_rows),
                'epe_m':statistics.mean(r['epe_m'] for r in complete),
                'runtime_total_video_medians_s':sum(r['runtime_median_s'] for r in complete)}
    comparison=[]
    for family,values in [('memory',[0,.001,.01,.05,.1]),('runtime_table',[0,.01,.05,.1,.5])]:
        for penalty in values:
            for model in ('linear','mlp','history_mlp','history_tree','fixed_48','fixed_64'):
                if model.startswith('fixed_'):identifier=model
                else:
                    cost='zero' if penalty==0 else family
                    identifier=next(c['config_id'] for c in decl['configs'] if c['model']==model and c['cost']==cost and c['lambda']==penalty)
                row={'penalty_family':family,'lambda':penalty,'model':model,'config_id':identifier,
                     'status':'complete' if identifier in by_config else 'incomplete_or_failed'}
                row.update(by_config.get(identifier,{}));comparison.append(row)
    a.outputs.mkdir(parents=True,exist_ok=True)
    out={'status':'complete' if len(by_config)==len(decl['configs']) and not failures else 'incomplete',
         'measured_runs_found':sum(map(len,records.values())),'expected_measured_runs':len(decl['jobs']),
         'configs_complete':len(by_config),'per_video':per_video,'comparison':comparison,'failures':failures,
         'artifact_audits':audits,
         'memory_average_definition':'time-weighted sampled live PyTorch allocator usage; allocated/reserved separate',
         'memory_peak_definition':'maximum allocator peak across measured passes/repetitions/videos',
         'baseline_reuse':'same measured fixed baselines referenced in every lambda sweep; not rerun per lambda',
         'measurement_protocol':decl.get('measurement_protocol'),
         'timing_limitations':decl.get('timing_limitations'),
         'selection':'none; Gardenia/Vivian choose settings before fresh test scores'}
    (a.outputs/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    fields=list(dict.fromkeys(k for row in comparison for k in row))
    with (a.outputs/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(comparison)
    print(json.dumps({k:out[k] for k in ('status','measured_runs_found','expected_measured_runs','configs_complete')}))


if __name__=='__main__':main()
