#!/usr/bin/env python3
"""Verify policy backups with batched remote receipts and retryable transport."""
import argparse,json,re,shlex,shutil,subprocess,sys,time,os
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.collection_backup import verify_bundle,atomic_json

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['host','identity','known-hosts','remote-spool','destination']:p.add_argument('--'+k,required=True)
 p.add_argument('--port',type=int,required=True);p.add_argument('--reserve-gib',type=float,default=.5);p.add_argument('--once',action='store_true');a=p.parse_args()
 dest=Path(a.destination).resolve();dest.mkdir(parents=True,exist_ok=True);remote=Path(a.remote_spool)
 if not remote.is_absolute() or a.reserve_gib<.5:raise ValueError('absolute spool and at least512MiB reserve required')
 control='/tmp/point4d-backup-%s-%s'%(a.host,a.port)
 options=['-i',a.identity,'-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+a.known_hosts,'-o','ControlMaster=auto','-o','ControlPersist=120','-o','ControlPath='+control]
 ssh=['ssh',*options,'-p',str(a.port),'ubuntu@'+a.host];checked=set();waited=False
 code="""import json
from pathlib import Path
root=Path(SPOOL);rows=[]
for p in sorted(root.glob('*.ready.json')):
 r=json.loads(p.read_text());ack=root/'acks'/(p.name.split('.')[0]+'.json')
 rows.append({'ready_name':p.name,'receipt':r,'ack':json.loads(ack.read_text()) if ack.exists() else None})
print(json.dumps(rows))
""".replace('SPOOL',repr(str(remote)))
 while True:
  try:
   rows=json.loads(subprocess.check_output(ssh+['python3 -c '+shlex.quote(code)],text=True,timeout=60))
   for row in rows:
    r=row['receipt'];identity=r['job_id'];name=row['ready_name']
    if not re.fullmatch('[0-9a-f]{24}',identity) or name!=identity+'.ready.json' or r['archive']!=str(remote/(identity+'.tar.gz')) or not re.fullmatch('[0-9a-f]{64}',r['sha256']):raise ValueError('Invalid remote backup receipt')
    archive=dest/(identity+'.tar.gz');local=dest/(identity+'.verified.json')
    if identity not in checked:
     if not archive.exists():
      if shutil.disk_usage(dest).free < r['bytes']+a.reserve_gib*2**30:
       if not waited:print('WAITING_FOR_LOCAL_STORAGE',flush=True);waited=True
       continue
      part=archive.with_suffix('.policy-partial');subprocess.run(['scp','-q',*options,'-P',str(a.port),'ubuntu@'+a.host+':'+r['archive'],str(part)],check=True,timeout=300)
      with part.open('rb') as f:os.fsync(f.fileno())
      verify_bundle(part,r['sha256']);part.replace(archive)
     else:verify_bundle(archive,r['sha256'])
     ack={'job_id':identity,'verified_sha256':r['sha256'],'bytes':r['bytes'],'storage':'local_verified','local_path':str(archive),'verified_utc':datetime.now(timezone.utc).isoformat()};atomic_json(local,ack);checked.add(identity);print('VERIFIED_LOCAL',identity,r['bytes'],flush=True)
    ack=json.loads(local.read_text())
    if archive.stat().st_size!=r['bytes'] or ack['verified_sha256']!=r['sha256']:raise ValueError('Changed verified backup')
    old=row['ack']
    if old and old.get('job_id')==identity and old.get('verified_sha256')==r['sha256'] and old.get('bytes')==r['bytes'] and old.get('storage')=='local_verified':continue
    target=remote/'acks'/(identity+'.json');cmd='mkdir -p '+shlex.quote(str(target.parent))+' && cat > '+shlex.quote(str(target)+'.tmp')+' && mv '+shlex.quote(str(target)+'.tmp')+' '+shlex.quote(str(target))
    subprocess.run(ssh+[cmd],input=json.dumps(ack),text=True,check=True,timeout=60);print('ACKNOWLEDGED',identity,flush=True)
   if a.once:return
   time.sleep(10)
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired,OSError) as e:
   print('RETRY_BACKUP_TRANSPORT',type(e).__name__,flush=True);time.sleep(5)
if __name__=='__main__':main()
