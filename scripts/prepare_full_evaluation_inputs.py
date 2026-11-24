#!/usr/bin/env python3
"""Prepare exact full-length evaluation scenes without tracking or model selection."""
import argparse,hashlib,json,re,shutil,sys,tarfile,time
from pathlib import Path
import requests
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.archive_stream import HTTPArchiveParts
from adaptive_point4d.pointodyssey import write_manifest_dir
from adaptive_point4d.input_bridge import prepare_rgb_inputs
REV='4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'
SCENES={'val':{'ani1_new_f':'animal1','ani16_new_':'animal16'},'test':{'dancingroom1_3rd2':'dancingroom','seminar_g110_0315_ego1':'seminar_g110_0315','ani12_new_f':'animal12'}}
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4*2**20),b''):h.update(chunk)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('split',choices=SCENES);p.add_argument('--root',type=Path,required=True);p.add_argument('--isolation-plan',type=Path,required=True);a=p.parse_args()
 root=a.root.resolve();root.mkdir(parents=True,exist_ok=True);wanted=SCENES[a.split];decl=json.loads(a.isolation_plan.read_text())['families']
 if a.split=='test' and (set(wanted.values())&(set(decl['train'])|set(decl['val']))):raise ValueError('test family leakage')
 if a.split=='val' and set(wanted.values())!=set(decl['val']):raise ValueError('validation declaration differs')
 receipt=root/(a.split+'-full-progress.json');rows=[]
 if receipt.exists():
  old=json.loads(receipt.read_text());rows=old['prepared'];assert old['revision']==REV
  for x in rows:
   for k in ('runner_manifest','sequence_manifest','ground_truth'):
    if digest(x[k])!=x['hashes'][k]:raise ValueError('prepared input changed')
 attempted={x['sequence_id'] for x in rows};failures=[]
 def save(status):
  d={'status':status,'split':a.split,'revision':REV,'scope':'full_original_video','prepared':rows,'failures':failures,'tracking_run':False,'test_tracking_scores_read':False,'isolation_plan_sha256':digest(a.isolation_plan)}
  t=receipt.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(receipt)
 if attempted==set(wanted):print('ALREADY_READY',a.split,flush=True);return
 save('downloading')
 stream=HTTPArchiveParts([(a.split+'.tar.gz',f'https://huggingface.co/datasets/aharley/pointodyssey/resolve/{REV}/{a.split}.tar.gz')],get=requests.get,on_event=lambda s:print(s,flush=True))
 current=None;folder=None
 def finish():
  if current not in wanted or current in attempted:return
  attempted.add(current);anno=folder/'anno.npz'
  try:
   with np.load(anno) as z:count=len(z['trajs_3d'])
   files=sorted((folder/'rgbs').glob('*.jpg'))
   if len(files)!=count or [int(re.search(r'(\d+)\.',f.name)[1]) for f in files]!=list(range(count)):raise ValueError('full RGB frame coverage differs from annotation length')
   out=root/'prepared'/current;diagnostic=current=='ani12_new_f'
   write_manifest_dir(anno,out/'imported',current,wanted[current],a.split,max_frames=0,max_points=32,lengths=(32,48,64,80,96,128),initial_registration_filter=True,diagnostic_projection=diagnostic)
   bridge=prepare_rgb_inputs(out/'imported',folder/'rgbs',anno,out/'inputs',diagnostic_only=diagnostic)
   row={'sequence_id':current,'scene_family_id':wanted[current],'split':a.split,'frame_count':count,'diagnostic_only':diagnostic,'projection_status':bridge['projection_status'],'annotation_sha256':digest(anno),'runner_manifest':str(out/'inputs/runner_manifest.json'),'sequence_manifest':str(out/'imported/sequence_manifest.json'),'ground_truth':str(out/'imported/ground_truth.json')}
   row['hashes']={k:digest(row[k]) for k in ('runner_manifest','sequence_manifest','ground_truth')};rows.append(row);save('downloading')
   if row['annotation_sha256']!=bridge['annotation_sha256']:raise ValueError('annotation hash changed')
   # Retain registered GT, RGBs and source hashes; source NPZ is a reproducible cache.
   anno.unlink();print('FULL_INPUT_READY',current,count,'diagnostic',diagnostic,flush=True)
  except Exception as e:failures.append({'sequence_id':current,'error':str(e)});print('FAILED_PREPARATION',current,str(e),flush=True);save('downloading')
 try:
  with tarfile.open(fileobj=stream,mode='r|gz') as tar:
   for m in tar:
    parts=Path(m.name).parts
    if not m.isfile() or len(parts)<3 or parts[0]!=a.split:continue
    scene=parts[1]
    if scene!=current:
     finish()
     if attempted==set(wanted):break
     current=scene;folder=root/'selected'/a.split/current
     print('SCENE',current,'selected' if current in wanted and current not in attempted else 'skip',flush=True)
    if current not in wanted or current in attempted:continue
    if parts[-1] not in ('anno.npz','scene_info.json') and not (len(parts)==4 and parts[2]=='rgbs' and parts[-1].endswith('.jpg')):continue
    dest=root/'selected'/Path(*parts)
    if not dest.resolve().is_relative_to(root/'selected'):raise ValueError('unsafe archive path')
    deadline=time.monotonic()+1800
    while shutil.disk_usage(root).free<m.size+2**30:
     save('waiting_for_storage')
     if time.monotonic()>deadline:raise RuntimeError('1 GiB reserve reached')
     time.sleep(10)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(m) as src,dest.open('wb') as dst:shutil.copyfileobj(src,dst)
   else:finish()
 finally:stream.close()
 save('ready' if len(rows)==len(wanted) else 'incomplete')
 if len(rows)!=len(wanted):raise SystemExit(2)
 print('FULL_SPLIT_READY',a.split,len(rows),flush=True)
if __name__=='__main__':main()
