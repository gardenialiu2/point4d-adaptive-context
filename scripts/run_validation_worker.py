#!/usr/bin/env python3
"""Detached task-owned sweep worker with deadline, recovery snapshot and deletion.

Requires explicit paid validation approval and a prior live off-host round-trip
receipt. No credential is embedded in source or output archives. Run on the
new task host, with the short-lived token file on /dev/shm.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptive_point4d.validation_recovery import TASK,verify_owner,bundle_outputs,verify_bundle,snapshot_then_delete

PINNED_CHECKPOINT_SHA256='dacdabdd8678da9f247f6ac51aefcd1771a94af4b677166a5683b6971c4950cb'


def write(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(path)


def best_effort_write(path,payload):
    """A full result disk must not prevent the off-host recovery API calls."""
    try:write(path,payload)
    except OSError as error:
        print('Recovery journal unavailable: '+type(error).__name__,file=sys.stderr,flush=True)


def execution_deadline(owner,now):
    """Validate explicit gates and constrain runtime to this host's paid cap.

    The one-hour reserve is for graceful recovery, not an API availability
    guarantee: deletion remains forbidden if no READY backup can be obtained.
    """
    if owner.get('task')!=TASK or owner.get('validation_sweep_approved') is not True:
        raise ValueError('explicit validation spending approval not recorded; preparation approval is insufficient')
    if owner.get('delete_after_backup_approved') is not True:
        raise ValueError('task instance deletion after verified backup must be authorized before work')
    if owner.get('off_host_roundtrip_verified') is not True:
        raise ValueError('live off-host backup round trip not verified')
    values={key:owner.get(key) for key in ('created_epoch','deadline_epoch','hourly_usd','spending_cap_usd')}
    values['storage_reserve_usd']=owner.get('storage_reserve_usd',1)
    if any(type(value) not in (int,float) or not math.isfinite(value) for value in values.values()):
        raise ValueError('owner deadline and cost fields must be finite numbers')
    if (values['created_epoch']>now or values['hourly_usd']<=0
            or not 0<=values['storage_reserve_usd']<values['spending_cap_usd']):
        raise ValueError('invalid creation time, hourly rate, or spending reserve')
    budget_deadline=values['created_epoch']+3600*(values['spending_cap_usd']-values['storage_reserve_usd'])/values['hourly_usd']
    deadline=min(values['deadline_epoch'],budget_deadline)
    if deadline<=now+3600:
        raise ValueError('deadline lacks one-hour backup/deletion reserve')
    return deadline


def terminate_child(child):
    """Stop our process group; a just-exited child must not skip recovery."""
    if child is None or child.poll() is not None:return
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        child.wait(timeout=30)


def validate_host_preparation(root,declaration_path,declared):
    """Require the completed CPU data/weight audit before the first GPU job.

    Preparation hashes the actual checkpoint and decoded inputs once. This gate
    binds that receipt to the current small frozen input artifacts; each actual
    run independently validates its loaded inputs and checkpoint as well.
    """
    receipt_path=Path(root)/'outputs/validation-host-prep/receipt.json'
    receipt_bytes=receipt_path.read_bytes()
    receipt=json.loads(receipt_bytes)
    if receipt.get('status')!='verified' or receipt.get('tracking_started') is not False:
        raise ValueError('host preparation is not a verified pretracking receipt')
    if receipt.get('checkpoint',{}).get('sha256')!=PINNED_CHECKPOINT_SHA256:
        raise ValueError('host preparation checkpoint hash differs from pinned weights')
    verified=receipt.get('verified_inputs')
    if not isinstance(verified,list):raise ValueError('host preparation lacks verified input identities')
    videos=declared.get('videos',[])
    if not videos or len(verified)!=len(videos):
        raise ValueError('host preparation video count differs from declaration')
    records={record.get('sequence_id'):record for record in verified}
    expected={video['sequence_id'] for video in videos}
    if len(records)!=len(verified) or set(records)!=expected:
        raise ValueError('host preparation video identities differ from declaration')
    for video in videos:
        name=video['sequence_id'];folder=Path(declaration_path).parent/'inputs'/name
        runner_path=folder/'runner_manifest.json'
        for filename,artifact in video['artifacts'].items():
            if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=artifact['sha256']:
                raise ValueError('frozen input artifact changed before tracking: '+name+'/'+filename)
        runner=json.loads(runner_path.read_text());bridge=runner['input_bridge'];record=records[name]
        if runner.get('sequence_id')!=name or runner.get('split')!='val':
            raise ValueError('frozen runner identity/split differs: '+name)
        for key in ('frame_count','query_count'):
            if record.get(key)!=video[key]:
                raise ValueError('host preparation input dimensions differ: '+name+'/'+key)
        for key in ('annotation_sha256','processed_images_sha256','query_uv_sha256','query_ids_sha256'):
            if not bridge.get(key) or record.get(key)!=bridge[key]:
                raise ValueError('host preparation input hash differs: '+name+'/'+key)
    return {'receipt':str(receipt_path),'sha256':hashlib.sha256(receipt_bytes).hexdigest(),
            'checkpoint_sha256':PINNED_CHECKPOINT_SHA256,'sequences':sorted(records)}


def recover(owner,request,outputs,backup,state,state_path,summary_argv):
    best_effort_write(state_path,state)
    try:
        summary=subprocess.run(summary_argv,cwd=ROOT,timeout=300)
        state['summary_exit_code']=summary.returncode
    except Exception as error:state['summary_error']=str(error)
    best_effort_write(state_path,state)
    try:
        backup.mkdir(exist_ok=True)
        receipt=bundle_outputs(outputs,backup/('validation-'+str(int(time.time()))+'.tar.gz'))
        verify_bundle(receipt['archive'],receipt)
        write(backup/'receipt.json',receipt)
    except Exception as error:
        # The full persistent-disk snapshot retains partial artifacts even if
        # the guest has no room left to create or journal the result archive.
        receipt={'archive_failed':True,'error':str(error)}
    name=TASK+'-'+owner['uuid']+'-'+str(int(time.time()))
    best_effort_write(backup/'checkpoint.json',{'name':name,'archive_receipt':receipt,
        'owner':{k:v for k,v in owner.items() if 'token' not in k}})
    while True:
        try:
            result=snapshot_then_delete(owner,request,
                confirmation=owner.get('delete_after_backup_approved') is True,checkpoint_name=name)
            best_effort_write(backup/'deletion.json',result)
            return result
        except Exception as error:
            best_effort_write(backup/'retry.json',{'error_type':type(error).__name__,
                'error':str(error),'epoch':time.time()})
            time.sleep(30)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--owner',type=Path,required=True)
    p.add_argument('--api-token-file',type=Path,required=True)
    p.add_argument('--declaration',type=Path,required=True)
    p.add_argument('--outputs',type=Path,default=ROOT/'outputs/validation-lambda-sweep')
    a=p.parse_args();owner=json.loads(a.owner.read_text())
    owner['deadline_epoch']=execution_deadline(owner,time.time())
    token_path=a.api_token_file.resolve()
    if not token_path.is_relative_to('/dev/shm'):raise ValueError('credential must be supplied through RAM-backed /dev/shm')
    token=token_path.read_text().strip();token_path.unlink()
    def request(path,data=None):
        req=urllib.request.Request('https://api.thundercompute.com:8443/v1'+path,
            data=None if data is None else json.dumps(data).encode(),
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json',
                     'Accept':'application/json','User-Agent':'point4d-validation/1.0'})
        with urllib.request.urlopen(req,timeout=30) as r:return json.load(r)
    if verify_owner(owner,request('/instances/list')) is None:raise ValueError('owned instance is absent')
    state={'task':TASK,'uuid':owner['uuid'],'jobs':[],'started_epoch':time.time(),'status':'running'}
    state_path=a.outputs/'supervisor.json'
    child=None
    class ShutdownRequested(Exception):pass
    def shutdown(signum,frame):
        raise ShutdownRequested('supervisor received signal '+str(signum))
    old_handlers={sig:signal.signal(sig,shutdown) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        declared=json.loads(a.declaration.read_text());a.outputs.mkdir(parents=True,exist_ok=True)
        write(state_path,state)
        state['host_preparation']=validate_host_preparation(ROOT,a.declaration,declared)
        write(state_path,state)
        for index,job in enumerate(declared['jobs']):
            now=time.time();durations=[x['wall_seconds'] for x in state['jobs']]
            remaining=len(declared['jobs'])-index
            forecast=(now-owner['created_epoch']+(sum(durations)/len(durations)*remaining if durations else 0)+3600)/3600*owner['hourly_usd']
            if now>=owner['deadline_epoch']-3600 or forecast>owner['spending_cap_usd']-owner.get('storage_reserve_usd',1):
                state['status']='stopped_with_recovery_reserve';break
            output=ROOT/job['output']
            if output.exists():raise FileExistsError('preserve prior attempt: '+str(output))
            log=a.outputs/'logs'/(str(index).zfill(3)+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            start=time.time()
            with log.open('xb') as stream:
                child=subprocess.Popen(job['run_argv'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    if time.time()>=owner['deadline_epoch']-3600:
                        terminate_child(child)
                        state['status']='tracking_stopped_for_backup_deadline';break
                    time.sleep(1)
                code=child.returncode;child=None
                if code==0 and state['status']=='running':
                    score=subprocess.run(job['score_argv'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
                    code=score.returncode
            state['jobs'].append({'job_id':job['job_id'],'status':'completed' if code==0 else 'failed',
                                 'exit_code':code,'wall_seconds':time.time()-start,'log':str(log.relative_to(ROOT))})
            write(state_path,state)
            if state['status']!='running':break
        else:state['status']='all_jobs_attempted'
    except Exception as e:
        state.update(status='worker_failed',error_type=type(e).__name__,error=str(e))
    finally:
        # Further graceful-stop signals must not interrupt backup/deletion.
        for sig in old_handlers:signal.signal(sig,signal.SIG_IGN)
        try:
            try:terminate_child(child)
            except Exception as error:state['child_stop_error']=str(error)
            recover(owner,request,a.outputs,ROOT/'recovery',state,state_path,
                [sys.executable,'scripts/summarize_requested_validation.py',
                 '--declaration',str(a.declaration),'--outputs',str(a.outputs)])
        finally:
            for sig,handler in old_handlers.items():signal.signal(sig,handler)


if __name__=='__main__':main()
