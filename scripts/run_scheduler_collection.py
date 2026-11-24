#!/usr/bin/env python3
"""Execute a frozen collection plan on separate GPUs, retaining all failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptive_point4d.scheduler_labels import validate_declaration, sha, export_boundary, validate_scoring_annotations
from adaptive_point4d.collection_backup import publish_bundle,wait_for_backup,verify_bundle
import hashlib


def execute(plan, gpu_ids, receipt_dir, upstream, checkpoint, resume_verified=False, backup_spool=None, backup_timeout=900, sequence_ids=None, prefix_chunks=None):
    manifests = validate_declaration(plan)
    receipt_dir = Path(receipt_dir)
    receipt_dir.mkdir(parents=True, exist_ok=False)
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError('unique GPU IDs required')
    # Validate every frozen input before launching any GPU job.
    completed=set()
    for index, (job, manifest) in enumerate(zip(plan['jobs'], manifests)):
        for key in ('input_manifest', 'sequence_manifest', 'ground_truth'):
            if sha(job[key]) != job['input_hashes'][key]:
                raise ValueError('frozen input changed: ' + key)
        if Path(job['output']).exists():
            if not resume_verified:
                raise FileExistsError(job['output'])
            run=json.loads((Path(job['output'])/'run.json').read_text())
            if run.get('input',{}).get('spec') != json.loads(Path(job['input_manifest']).read_text()):
                raise ValueError('existing job used a different input manifest')
            export_boundary(job['output'],manifest,job['ground_truth'],job['prefix_chunks'])
            if backup_spool is None:
                raise ValueError('resuming requires a verified off-host backup')
            identity=hashlib.sha256(json.dumps({'output':str(Path(job['output']).resolve()),'inputs':job['input_hashes']},sort_keys=True).encode()).hexdigest()[:24]
            ready=Path(backup_spool)/(identity+'.ready.json')
            backup=json.loads(ready.read_text())
            archived=verify_bundle(backup['archive'],backup['sha256'])
            if archived['job'] != job:
                raise ValueError('resumed backup job differs from frozen plan')
            wait_for_backup(backup,backup_spool,backup_timeout)
            completed.add(index)
    if backup_spool is None:
        raise ValueError('off-host backup spool is required before GPU execution')
    selected=set(sequence_ids) if sequence_ids else {m.sequence_id for m in manifests}
    if not selected or not selected <= {m.sequence_id for m in manifests}:
        raise ValueError('unknown or empty sequence shard')
    if prefix_chunks is not None and (not prefix_chunks or not set(prefix_chunks) <= {job['prefix_chunks'] for job in plan['jobs']}):
        raise ValueError('unknown or empty boundary subset')
    pending=queue.Queue()
    for index, pair in enumerate(zip(plan['jobs'], manifests)):
        if index not in completed and pair[1].sequence_id in selected and (prefix_chunks is None or pair[0]['prefix_chunks'] in prefix_chunks):
            validate_scoring_annotations(pair[1], pair[0]['ground_truth'], pair[0]['prefix_chunks'])
            pending.put((index, *pair))
    failed=threading.Event()
    def worker(gpu):
        while not failed.is_set():
            try: index, job, manifest=pending.get_nowait()
            except queue.Empty: return
            record={'index':index,'gpu':gpu,'output':job['output'],'status':'started'}
            path=receipt_dir/f'job-{index:03d}.json'
            def save():
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
            save()
            backup=None
            try:
                argv=[sys.executable, 'scripts/collect_triples.py', '--manifest', job['input_manifest'],
                      '--sequence-manifest', job['sequence_manifest'], '--prefix-chunks', str(job['prefix_chunks']),
                      '--scoring-start-frame', str(manifest.frame_ids[40*job['prefix_chunks']+max(manifest.lengths)]),
                      '--output', job['output'], '--upstream-root', str(upstream), '--checkpoint', str(checkpoint)]
                record['argv']=argv;save()
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
                with (receipt_dir/f'job-{index:03d}.log').open('x') as log:
                    subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                                   cwd=Path(__file__).resolve().parents[1])
                rows=export_boundary(job['output'],manifest,job['ground_truth'],job['prefix_chunks'])
                (receipt_dir/f'job-{index:03d}-rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
                backup=publish_bundle(job['output'],job,backup_spool,
                    rows=receipt_dir/f'job-{index:03d}-rows.json',log=receipt_dir/f'job-{index:03d}.log')
                record.update(status='awaiting_backup',backup=backup);save()
                record['backup_ack']=wait_for_backup(backup,backup_spool,backup_timeout)
                record['status']='completed_audited'
            except Exception as error:
                record.update(status='failed',error_type=type(error).__name__,error=str(error));failed.set()
                if backup is None and Path(job['output']).exists():
                    try:
                        backup=publish_bundle(job['output'],job,backup_spool,log=receipt_dir/f'job-{index:03d}.log')
                        record['backup']=backup;save()
                        record['backup_ack']=wait_for_backup(backup,backup_spool,backup_timeout)
                    except Exception as backup_error:
                        record['backup_error']=str(backup_error)
            finally:
                save();pending.task_done()
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        list(pool.map(worker,gpu_ids))
    result={'status':'failed' if failed.is_set() else 'completed','not_started':pending.qsize(),
            'verified_existing':len(completed),'attempted':len(list(receipt_dir.glob('job-???.json'))),'automatic_retries':0}
    (receipt_dir/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--gpus',nargs='+',required=True)
    p.add_argument('--receipts',type=Path,required=True)
    p.add_argument('--upstream-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--resume-verified',action='store_true',help='Audit and skip completed boundaries; incomplete outputs still fail')
    p.add_argument('--backup-spool',type=Path,required=True)
    p.add_argument('--backup-timeout',type=float,default=900)
    p.add_argument('--sequence-ids',nargs='+')
    p.add_argument('--prefix-chunks',nargs='+',type=int,help='Optional subset for the first real backup gate')
    a=p.parse_args()
    result=execute(json.loads(a.plan.read_text()),a.gpus,a.receipts,a.upstream_root,a.checkpoint,a.resume_verified,a.backup_spool,a.backup_timeout,a.sequence_ids,a.prefix_chunks)
    print(json.dumps(result));sys.exit(2 if result['status']=='failed' else 0)
