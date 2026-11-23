#!/usr/bin/env python3
"""Launch four independent GPU shards; keep every scene on one physical GPU."""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

from run_five_scene_sweep import ROOT, load_cohort, write_json, sha, utc_now


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=5400)
    args=p.parse_args()
    cohort=load_cohort(args.cohort)
    groups={i:[] for i in range(4)}
    for clip in cohort['clips']:
        gpu=clip['gpu_index']
        if type(gpu) is not int or gpu not in groups: raise ValueError('Bad GPU assignment')
        groups[gpu].append(clip['key'])
    if sorted(map(len,groups.values())) != [1,1,1,2]: raise ValueError('Expected 2/1/1/1 scene assignment')
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    if len(uuids)!=4: raise ValueError('Require exactly four visible physical GPUs')
    args.output.mkdir(parents=True,exist_ok=False)
    receipt={'status':'running','started_utc':utc_now(),'cohort_sha256':sha(args.cohort),
             'gpu_uuids':uuids,'assignments':groups,'cpu_threads_per_worker':4,'jobs':[]}
    write_json(args.output/'launch.json',receipt)
    processes=[]
    def interrupted(signum, frame):
        raise SystemExit(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for gpu,clips in groups.items():
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'4',
                 'OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONHASHSEED':'0'}
            argv=[sys.executable,str(ROOT/'scripts/run_five_scene_sweep.py'),'--cohort',str(args.cohort.resolve()),
                  '--clips',*clips,'--output',str((args.output/f'gpu{gpu}').resolve()),
                  '--execute','--max-seconds',str(args.max_seconds)]
            log=(args.output/f'gpu{gpu}-launch.log').open('x')
            proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append((gpu,proc,log))
            receipt['jobs'].append({'gpu_index':gpu,'pid':proc.pid,'clips':clips,'argv':argv})
        write_json(args.output/'launch.json',receipt)
        deadline=time.monotonic()+args.max_seconds+30
        while any(p.poll() is None for _,p,_ in processes):
            if time.monotonic()>deadline: raise TimeoutError('Parallel launch deadline reached')
            time.sleep(2)
        codes={str(g):p.returncode for g,p,_ in processes}
        receipt.update(status='completed' if all(c==0 for c in codes.values()) else 'partial_with_failures',returncodes=codes)
    except BaseException as exc:
        receipt.update(status='launcher_failed',error_type=type(exc).__name__,error=str(exc))
        for _,proc,_ in processes:
            if proc.poll() is None: os.killpg(proc.pid, signal.SIGTERM)
        for _,proc,_ in processes:
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL);proc.wait()
        raise
    finally:
        for _,_,log in processes: log.close()
        receipt['finished_utc']=utc_now();write_json(args.output/'launch.json',receipt)
    return 0 if receipt['status']=='completed' else 2


if __name__=='__main__': raise SystemExit(main())
