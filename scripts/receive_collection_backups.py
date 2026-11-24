#!/usr/bin/env python3
"""Pull, verify and acknowledge boundary backups on the user's computer."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.collection_backup import verify_bundle,atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('host','identity','known-hosts','remote-spool','destination'):p.add_argument('--'+key,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--reserve-gib',type=float,default=3)
    p.add_argument('--once',action='store_true')
    a=p.parse_args();destination=Path(a.destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    ssh=['ssh','-i',a.identity,'-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+a.known_hosts,'-p',str(a.port),'ubuntu@'+a.host]
    remote=Path(a.remote_spool)
    if not remote.is_absolute():raise ValueError('absolute remote spool required')
    acknowledged=set()
    while True:
        listing=subprocess.check_output(ssh+['find '+shlex.quote(str(remote))+" -maxdepth 1 -name '*.ready.json' -type f"],text=True,timeout=30)
        for item in sorted(listing.splitlines()):
            ready=Path(item)
            if ready.parent!=remote or not re.fullmatch('[0-9a-f]{24}\\.ready\\.json',ready.name):raise ValueError('unexpected spool path')
            if ready.name.split('.')[0] in acknowledged:continue
            receipt=json.loads(subprocess.check_output(ssh+['cat '+shlex.quote(item)],text=True,timeout=30))
            identity=ready.name.split('.')[0]
            if receipt['job_id']!=identity or receipt['archive']!=str(remote/(identity+'.tar.gz')) or not re.fullmatch('[0-9a-f]{64}',receipt['sha256']):raise ValueError('invalid ready receipt')
            archive=destination/(identity+'.tar.gz');ack_path=destination/(identity+'.verified.json')
            if not ack_path.exists():
                if shutil.disk_usage(destination).free < receipt['bytes']+a.reserve_gib*2**30:raise RuntimeError('local disk reserve reached; backups paused without acknowledgement')
                partial=archive.with_suffix('.partial')
                if not archive.exists():
                    subprocess.run(['scp','-i',a.identity,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+a.known_hosts,'-P',str(a.port),'ubuntu@'+a.host+':'+shlex.quote(receipt['archive']),str(partial)],check=True,timeout=600)
                    with partial.open('rb') as f:os.fsync(f.fileno())
                    verify_bundle(partial,receipt['sha256']);partial.replace(archive)
                else:verify_bundle(archive,receipt['sha256'])
                ack={'job_id':identity,'verified_sha256':receipt['sha256'],'bytes':receipt['bytes'],'storage':'local_verified','local_path':str(archive),'verified_utc':datetime.now(timezone.utc).isoformat()}
                atomic_json(ack_path,ack)
                print('BACKED_UP',identity,receipt['bytes'],flush=True)
            ack=json.loads(ack_path.read_text())
            if not archive.is_file() or archive.stat().st_size!=receipt['bytes'] or ack['verified_sha256']!=receipt['sha256']:raise ValueError('previous local backup changed')
            verify_bundle(archive,receipt['sha256'])
            target=remote/'acks'/(identity+'.json')
            command='mkdir -p '+shlex.quote(str(target.parent))+' && cat > '+shlex.quote(str(target)+'.tmp')+' && mv '+shlex.quote(str(target)+'.tmp')+' '+shlex.quote(str(target))
            subprocess.run(ssh+[command],input=json.dumps(ack),text=True,check=True,timeout=30)
            acknowledged.add(identity)
        if a.once:return
        time.sleep(10)

if __name__=='__main__':main()
