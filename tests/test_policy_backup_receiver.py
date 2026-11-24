"""Synthetic backup transport checks; no Point4D inference."""
import importlib.util,json,shutil,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from adaptive_point4d.collection_backup import publish_bundle,digest
SPEC=importlib.util.spec_from_file_location('policy_receiver',Path(__file__).resolve().parents[1]/'scripts/receive_policy_backups.py');M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)

def fixture(tmp_path):
 source=tmp_path/'source.json';source.write_text('{}');folder=tmp_path/'synthetic';folder.mkdir();(folder/'run.json').write_text('{"measured":false}')
 job={k:str(source) for k in ['input_manifest','sequence_manifest','ground_truth']};job['input_hashes']={k:digest(source) for k in job}
 spool=tmp_path/'spool';r=publish_bundle(folder,job,spool);dest=tmp_path/'local';dest.mkdir();shutil.copyfile(r['archive'],dest/(r['job_id']+'.tar.gz'))
 return spool,r,dest

def argv(monkeypatch,spool,dest):
 monkeypatch.setattr(sys,'argv',['receiver','--host','synthetic','--port','2222','--identity','unused','--known-hosts','unused','--remote-spool',str(spool),'--destination',str(dest),'--once'])

def test_existing_verified_remote_ack_needs_no_additional_ssh_write(tmp_path,monkeypatch):
 spool,r,dest=fixture(tmp_path);argv(monkeypatch,spool,dest)
 ack={'job_id':r['job_id'],'verified_sha256':r['sha256'],'bytes':r['bytes'],'storage':'local_verified'}
 monkeypatch.setattr(M.subprocess,'check_output',lambda *a,**kw:json.dumps([{'ready_name':r['job_id']+'.ready.json','receipt':r,'ack':ack}]))
 monkeypatch.setattr(M.subprocess,'run',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('already acknowledged archive must not cause another transport call')))
 M.main();assert (dest/(r['job_id']+'.verified.json')).exists()

def test_transient_transport_failure_is_retried_without_losing_backup(tmp_path,monkeypatch):
 spool,r,dest=fixture(tmp_path);argv(monkeypatch,spool,dest);calls=[]
 def poll(*a,**kw):
  calls.append('poll')
  if len(calls)==1:raise subprocess.CalledProcessError(255,'synthetic ssh')
  return json.dumps([{'ready_name':r['job_id']+'.ready.json','receipt':r,'ack':None}])
 monkeypatch.setattr(M.subprocess,'check_output',poll);monkeypatch.setattr(M.time,'sleep',lambda x:None)
 ack=[];monkeypatch.setattr(M.subprocess,'run',lambda *a,**kw:ack.append(json.loads(kw['input'])))
 M.main();assert len(calls)==2 and ack[0]['verified_sha256']==r['sha256']
