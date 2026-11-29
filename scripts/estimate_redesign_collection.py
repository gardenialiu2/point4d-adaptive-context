#!/usr/bin/env python3
"""Forecast collection from exact calls and one preserved measured A100 ledger.

This produces a prelaunch estimate, never new measured GPU results or spending authorization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--sample',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ledger=json.loads((a.sample/'pass_ledger.json').read_text());run=json.loads((a.sample/'run.json').read_text())
    rates={int(k.split('_')[1]):v[0]['costs']['runtime_s'] for k,v in ledger.items() if k.startswith('branch_')}
    initial=ledger['shared_prefix'][0]['costs']['runtime_s']
    plans=[json.loads(f.read_text()) for f in a.training.glob('*.json') if f.name.endswith('-job.json')]
    mixed=[j for j in plans if j['policy']!='fixed48'];control=[j for j in plans if j['policy']=='fixed48']
    def stage(jobs):
        sec=0;count=0
        for j in jobs:
            prefix=j['prefix_lengths'];sec+=initial+sum(rates[n] for n in prefix[1:]);count+=len(prefix)
            for n,windows in j['branch_calls'].items():
                sec+=rates[int(n)]+(len(windows)-1)*rates[48];count+=len(windows)
        return {'boundaries':len(jobs),'candidate_calls':len(jobs)*6,'all_model_calls':count,
                'forecast_inference_seconds':sec,'model_reload_seconds':len(jobs)*run['model_loading_seconds'],
                'input_load_and_serialization_allowance_seconds':len(jobs)*15,
                'forecast_hours_before_setup_and_reserves':(sec+len(jobs)*(run['model_loading_seconds']+15))/3600}
    m,c=stage(mixed),stage(control)
    def price(stages):
        core=sum(s['forecast_hours_before_setup_and_reserves'] for s in stages)
        # Upper range permits slower GPU/data/serialization/failure handling; it is a scenario, not an empirical CI.
        low=core+0.25+0.5+0.25+0.25+0.25
        high=core*1.5+0.25+3+0.5+0.5+0.25
        return {'forecast_hours_low':low,'forecast_hours_upper':high,
                'forecast_usd_low':low*1.09,'forecast_usd_upper':high*1.09,
                'hourly_gpu_usd':1.09,'gpu':'one A100 80GB','persistent_disk_gb':100,
                'included_base_disk':True,'additional_disk_not_included':True,
                'setup_download_hours':[.5,3], 'provisioning_hours':.25,
                'warmup_profile_repetition_hours':[.25,.5],'backup_hours':[.25,.5],
                'deletion_reserve_hours':.25,'failure_allowance':'50% of execution/loading/I/O in upper scenario'}
    max_alloc=max(r['costs']['peak_cuda_allocated_bytes'] for v in ledger.values() for r in v)
    max_reserved=max(r['costs']['peak_cuda_reserved_bytes'] for v in ledger.values() for r in v)
    result={'status':'prelaunch_estimate_not_spending_authorization','measured_redesign_gpu_boundaries':0,
        'historical_timing_source':{'run_sha256':hashlib.sha256((a.sample/'run.json').read_bytes()).hexdigest(),
            'ledger_sha256':hashlib.sha256((a.sample/'pass_ledger.json').read_bytes()).hexdigest(),
            'hardware':run['hardware'],'candidate_seconds_by_length':rates,'initial48_seconds':initial,
            'peak_allocated_bytes':max_alloc,'peak_reserved_bytes':max_reserved},
        'timing_limit':'one historical six-branch animal8 boundary on A100; forecast requires first real redesign boundary gate',
        'terminal_continuations':'charged as full48 conservatively; repeated prefixes and model loads charged per boundary',
        'mixed48':m,'fixed48_control40':c,'mixed48_only_cost':price([m]),'mixed48_plus_control40_cost':price([m,c]),
        'hypothetical_control48_upper_cost':price([m,{**c,'forecast_hours_before_setup_and_reserves':c['forecast_hours_before_setup_and_reserves']*48/40}]),
        'control_shortage':'40 additional same-video fixed48 states available; 40 matched mixed rows predeclared; no 48-row control claimed',
        'excluded_scope':'full learned-policy validation/test (policies, grids, fresh cohort durations absent); extra disk, ongoing snapshot storage; other project instances',
        'snapshot_rate_usd_per_gb_hour':.00006849,'snapshot_100gb_usd_per_day':100*.00006849*24,
        'stop_rule':'one real training boundary, audit+durable backup, then recalculate upper forecast; no expansion beyond recorded cap',
        'requires_before_cap_request':['fresh cohort input preparation or explicit documented shortage','operational autonomous host backup and deletion controller','Vivian versioned collection contract']}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('mixed48','fixed48_control40','mixed48_only_cost','mixed48_plus_control40_cost')},indent=2))


if __name__=='__main__':main()
