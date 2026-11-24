"""Pull a deterministic, score-blind 10/2/3 cohort from official archives."""
from pathlib import Path
import hashlib,json,re,sys,time,tarfile,shutil,io,threading
import argparse
import requests
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('split',choices=('train','val','test'))
parser.add_argument('--data-root',type=Path,required=True)
parser.add_argument('--prepared-root',type=Path,required=True)
parser.add_argument('--reserve-gib',type=float,default=4)
parser.add_argument('--wait-for-storage-seconds',type=float,default=1800)
parser.add_argument('--resume',action='store_true',help='Preserve validated scenes; replay the archive stream to reach remaining scenes')
parser.add_argument('--isolation-plan',type=Path,help='Required for test: frozen train/validation family declaration')
parser.add_argument('--release-prepared-annotations',action='store_true',help='Test only: release reproducible source annotation cache after verified preparation')
args=parser.parse_args()
BASE=args.data_root.resolve()
minimum_reserve = 0.5 if args.split=='test' and args.release_prepared_annotations else 3
if not np.isfinite(args.reserve_gib) or args.reserve_gib < minimum_reserve:
 raise ValueError(f'at least {minimum_reserve:g} GiB reserve required')
if args.release_prepared_annotations and args.split!='test':raise ValueError('inline cache release is test-only')
REV='4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'
EXCLUDED={'robot4','scene_d78','animal14','robot1','egobody','cnb_dlab_0215','animal10'}
split_arg=args.split
assert split_arg in ('train','val','test')
COUNTS={split_arg:{'train':10,'val':2,'test':3}[split_arg]}
TEST_SCENES={'dancingroom1_3rd2':'dancingroom','seminar_g110_0315_ego1':'seminar_g110_0315','ani12_new_f':'animal12'}
if split_arg=='test':
 if args.isolation_plan is None:raise ValueError('test preparation requires an explicit train/validation isolation plan')
 declaration=json.loads(args.isolation_plan.read_text())
 if set(declaration['families'])!={'train','val'}:raise ValueError('train/validation family declaration required')
 training_families=set(declaration['families']['train'])|set(declaration['families']['val'])
 if training_families & set(TEST_SCENES.values()):raise ValueError('reserved test family overlaps training or validation')
 EXCLUDED |= training_families
else:
 EXCLUDED |= {'dancingroom','seminar_g110_0315','animal12','animal15','scene_recording_20210910_S05_S06'}
if split_arg=='train':EXCLUDED |= {'animal1','animal16'}
BASE.mkdir(parents=True,exist_ok=True)
FRAMES=1000

def family(name):
 if name in TEST_SCENES:return TEST_SCENES[name]
 s=re.sub(r'_(?:ego\d*|3rd|first|third)$','',name)
 m=re.match(r'(?:ani(?:mal)?)(\d+)',s)
 if m:return 'animal'+m[1]
 m=re.match(r'(?:character|r)(\d+)',s)
 if m:return 'robot'+m[1]
 if s.startswith('scene_d78'):return 'scene_d78'
 if s.startswith('egobody'):return 'egobody'
 if s.startswith('cnb_dlab_0215'):return 'cnb_dlab_0215'
 if s.startswith('dancingroom'):return 'dancingroom'
 if s.startswith('scene_recording_'):return re.sub(r'_\d+$','',s)
 return re.sub(r'_(?:new_)?f$','',s)

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.archive_stream import HTTPArchiveParts

class Parts(HTTPArchiveParts):
 def __init__(self,names):
  super().__init__([(name,f'https://huggingface.co/datasets/aharley/pointodyssey/resolve/{REV}/{name}') for name in names],
                   get=requests.get,on_event=lambda message:print(message,flush=True))

selected=[]; rejected=[]; seen=set(EXCLUDED)
receipt=BASE/(split_arg+'-progress.json')
if receipt.exists():
 if not args.resume:raise FileExistsError('existing preparation receipt; use --resume after reviewing it')
 previous=json.loads(receipt.read_text())
 if previous['revision']!=REV or previous['requested_counts']!=COUNTS or previous['frames_per_clip']!=FRAMES:raise ValueError('resume protocol differs')
 if split_arg=='test' and previous.get('isolation_plan_sha256')!=sha(args.isolation_plan):raise ValueError('test isolation declaration changed')
 selected=previous['selected'];rejected=previous['rejected']
 for scene in selected:
  if split_arg=='test' and TEST_SCENES.get(scene['sequence_id'])!=scene['scene_family_id']:raise ValueError('unreserved test identity in resume receipt')
  spec=json.loads(Path(scene['input_manifest']).read_text());bridge=spec['input_bridge']
  if spec['split']!=split_arg or bridge['projection_status']!='passed':raise ValueError('invalid prior prepared scene')
  for key in ('sequence_manifest','ground_truth'):
   if sha(Path(scene[key]))!=bridge[key+'_sha256']:raise ValueError('prepared contract changed')
  seen.add(scene['scene_family_id'])
 print('RESUMING',len(selected),'validated scenes; archive stream must be replayed',flush=True)
def save(status):
 data={'status':status,'dataset':'aharley/pointodyssey','revision':REV,'requested_counts':COUNTS,
       'frames_per_clip':FRAMES,'selection_rule':('exact reserved test identities; no prediction scores' if split_arg=='test' else 'archive order, first eligible distinct canonical family; no prediction scores'),
       'reserved_test_scenes':TEST_SCENES if split_arg=='test' else None,
       'isolation_plan_sha256':sha(args.isolation_plan) if split_arg=='test' else None,
       'excluded_families':sorted(EXCLUDED),'selected':selected,'rejected':rejected,
       'measured':False,'inference_run':False,'test_scores_read':False,
       'family_review':'canonical naming isolation checked; semantic scene independence still requires visual/metadata review'}
 tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(receipt)

for split,wanted in COUNTS.items():
 names=[f'train.tar.gz.part{x}' for x in ('aa','ab','ac','ad')] if split=='train' else [f'{split}.tar.gz']
 stream=Parts(names); count=sum(s['split']==split for s in selected); current=None; chosen=False; folder=None; meta={}; sourcefiles=0
 def finish():
  global count,current,chosen,folder,meta,sourcefiles
  if not current or not chosen:return
  rgbs=sorted((folder/'rgbs').glob('*')); anno=folder/'anno.npz'
  try:
   if len(rgbs)!=FRAMES or not anno.is_file():raise ValueError('fewer than 1000 RGBs or missing annotations')
   with np.load(anno,allow_pickle=False) as a:
    key='trajs_3d' if 'trajs_3d' in a else 'trajs_2d'
    shape=list(a[key].shape)
    if shape[0]<FRAMES:raise ValueError('annotations shorter than 1000')
    annokeys=list(a.files)
   sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
   from adaptive_point4d.pointodyssey import write_manifest_dir
   from adaptive_point4d.input_bridge import prepare_rgb_inputs
   prepared=args.prepared_root.resolve()/current
   write_manifest_dir(anno,prepared/'imported',current,family(current),split,max_frames=FRAMES,max_points=32,lengths=(32,48,64,80,96,128),initial_registration_filter=True)
   prepare_rgb_inputs(prepared/'imported',folder/'rgbs',anno,prepared/'inputs')
   rgbhash=hashlib.sha256()
   for p in rgbs:rgbhash.update(p.name.encode());rgbhash.update(bytes.fromhex(sha(p)))
   selected.append({'split':split,'sequence_id':current,'scene_family_id':family(current),
                    'sequence_manifest':str(prepared/'imported/sequence_manifest.json'),
                    'ground_truth':str(prepared/'imported/ground_truth.json'),
                    'input_manifest':str(prepared/'inputs/runner_manifest.json'),
                    'source_frames_available':shape[0],'annotation_shape':shape,'annotation_keys':annokeys,
                    'selected_frame_ids':[0,FRAMES-1],'rgb_count':len(rgbs),'path':str(folder),
                    'annotation_sha256':sha(anno),'selected_rgb_sha256':rgbhash.hexdigest(),
                    'metadata':meta,'scene_info_sha256':sha(folder/'scene_info.json') if (folder/'scene_info.json').exists() else None})
   seen.add(family(current));count+=1;print('SELECTED',split,current,count,'of',wanted,flush=True)
  except Exception as e:
   rejected.append({'split':split,'scene':current,'reason':str(e)})
   print('REJECTED',split,current,str(e),flush=True)
  save('pulling')
  if args.release_prepared_annotations:
   from release_scheduler_annotation_cache import release
   release(BASE,splits=('test',))
 try:
  with tarfile.open(fileobj=stream,mode='r|gz') as tar:
   for m in tar:
    parts=Path(m.name).parts
    if len(parts)<3 or parts[0]!=split or not m.isfile():continue
    scene=parts[1]
    if scene!=current:
     finish()
     if count>=wanted:break
     current=scene;meta={};folder=BASE/'selected'/split/scene
     chosen=family(scene) not in seen and not any(r.get('scene')==scene and r.get('reason')=='list index out of range' for r in rejected) and (split!='val' or scene in {'ani1_new_f','ani16_new_'}) and (split!='test' or scene in TEST_SCENES)
     print('SCENE',split,scene,'eligible' if chosen else 'excluded-family',flush=True)
     if not chosen:rejected.append({'split':split,'scene':scene,'reason':'excluded/already-selected family: '+family(scene)})
    if not chosen:continue
    leaf=parts[-1];take=leaf in ('anno.npz','scene_info.json')
    if len(parts)==4 and parts[2]=='rgbs':
     match=re.search(r'(\d+)\.(jpg|png)$',leaf);take=bool(match and int(match.group(1))<FRAMES)
    if not take:continue
    out=(BASE/'selected'/Path(*parts)).resolve()
    if not out.is_relative_to((BASE/'selected').resolve()):raise ValueError('unsafe archive path')
    deadline=time.monotonic()+args.wait_for_storage_seconds
    reported=False
    while shutil.disk_usage(BASE).free<m.size+args.reserve_gib*1024**3:
     if not reported:
      print('WAITING_FOR_STORAGE',m.name,'member_bytes',m.size,'free_bytes',shutil.disk_usage(BASE).free,flush=True)
      save('waiting_for_storage');reported=True
     if time.monotonic()>=deadline:raise ValueError(f'storage reserve reached before {m.name}: member_bytes={m.size}, free_bytes={shutil.disk_usage(BASE).free}')
     time.sleep(10)
    if reported:save('pulling')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tar.extractfile(m) as src,out.open('wb') as dst:shutil.copyfileobj(src,dst)
    if leaf=='scene_info.json':meta=json.loads(out.read_text())
   else:finish()
 except Exception as e:
  rejected.append({'split':split,'error':str(e)});print('ERROR',split,repr(e),flush=True)
 finally:stream.close()
 save('pulling')
 if count<wanted:print('SHORTFALL',split,count,wanted,flush=True)
save('downloaded_pending_family_review' if all(sum(s['split']==k for s in selected)==v for k,v in COUNTS.items()) else 'incomplete_cohort')
print('FINISHED',len(selected),flush=True)
if not all(sum(s['split']==k for s in selected)==v for k,v in COUNTS.items()):sys.exit(2)
