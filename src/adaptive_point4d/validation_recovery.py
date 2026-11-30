"""Exact-owner recovery operations; API transport is injected and separately armed.

No resource mutation is possible just by importing this module. The worker must
be stopped before checkpointing. A READY off-host snapshot precedes deletion.
"""
from pathlib import Path
import hashlib
import io
import json
import tarfile
import time

TASK='point4d-validation-sweep-20261129'
PROTECTED_PREEXISTING_UUIDS=frozenset(('j06d9c9h','9vit2oji'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify_owner(owner,instances):
    if owner.get('task')!=TASK or not owner.get('creation_recorded'):
        raise ValueError('no task creation ownership record')
    protected=PROTECTED_PREEXISTING_UUIDS | set(owner.get('protected_preexisting_uuids',[]))
    if not owner.get('uuid') or owner['uuid'] in protected:
        raise ValueError('preexisting or missing UUID; refuses task mutation')
    if not isinstance(instances,dict):raise ValueError('unexpected instance inventory')
    matches=[key for key,row in instances.items() if row.get('uuid')==owner['uuid']]
    if matches and matches != [str(owner['id'])]:
        raise ValueError('task UUID moved or is duplicated in inventory')
    item=instances.get(str(owner['id']))
    if item is None:return None
    if item.get('uuid')!=owner['uuid']:raise ValueError('numeric ID has been reused')
    return item


def bundle_outputs(output,destination):
    """Bundle predictions/failure records; source RGB, weights and secrets stay out."""
    root=Path(output).resolve();destination=Path(destination)
    if not root.is_dir():raise ValueError('result directory is missing; no empty-success backup')
    paths=[]
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('refuse backup symlink')
        if p.is_file():
            if p.suffix not in ('.json','.jsonl','.npz','.log','.csv','.tmp'):
                raise ValueError('unexpected output; refuses possible secret/non-result file')
            paths.append(p)
    if destination.exists():raise FileExistsError(destination)
    manifest={str(p.relative_to(root)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in paths}
    with tarfile.open(destination,'w:gz') as tar:
        b=json.dumps(manifest,sort_keys=True).encode();m=tarfile.TarInfo('manifest.json');m.size=len(b);tar.addfile(m,io.BytesIO(b))
        for p in paths:tar.add(p,arcname='results/'+str(p.relative_to(root)),recursive=False)
    return {'archive':str(destination),'sha256':digest(destination),'bytes':destination.stat().st_size,'members':manifest}


def verify_bundle(path,receipt):
    if digest(path)!=receipt['sha256']:raise ValueError('outer archive differs')
    with tarfile.open(path) as tar:
        seen={};embedded=None
        for member in tar:
            if member.name=='manifest.json':
                if embedded is not None or not member.isfile():raise ValueError('invalid archived manifest')
                embedded=json.load(tar.extractfile(member))
                continue
            if not member.isfile() or not member.name.startswith('results/') or '..' in Path(member.name).parts:
                raise ValueError('unsafe archived member')
            name=member.name[len('results/'):]
            if name in seen:raise ValueError('duplicate archived member')
            seen[name]={'sha256':hashlib.sha256(tar.extractfile(member).read()).hexdigest(),'bytes':member.size}
    if embedded!=receipt['members'] or seen!=receipt['members']:raise ValueError('inner member mismatch')
    return True


def snapshot_then_delete(owner,request,*,confirmation,checkpoint_name,wait=time.sleep,
                         monotonic=time.monotonic,timeout=1800):
    if confirmation is not True:raise ValueError('explicit task-resource deletion approval required')
    current=verify_owner(owner,request('/instances/list'))
    if current is None:return {'status':'already_absent','uuid':owner['uuid']}
    if not checkpoint_name.startswith(TASK+'-'+owner['uuid']+'-'):
        raise ValueError('checkpoint name is not bound to owned task UUID')
    existing=[r for r in request('/snapshots/list') if r.get('name')==checkpoint_name]
    if len(existing)>1:raise ValueError('ambiguous backup acknowledgement')
    if not existing:
        # Listing snapshots may take time; never trust an earlier numeric ID
        # when issuing the mutation that captures its disk.
        if verify_owner(owner,request('/instances/list')) is None:
            return {'status':'already_absent','uuid':owner['uuid']}
        request('/snapshots/create',{'instanceId':str(owner['id']),'name':checkpoint_name})
    until=monotonic()+timeout
    while monotonic()<until:
        found=[r for r in request('/snapshots/list') if r.get('name')==checkpoint_name]
        if len(found)>1:raise ValueError('ambiguous backup acknowledgement')
        if found and str(found[0].get('status')).upper()=='READY':
            snapshot=found[0];break
        wait(5)
    else:raise TimeoutError('off-host backup not READY; deletion refused')
    current=verify_owner(owner,request('/instances/list'))
    if current is not None:request('/instances/'+str(owner['id'])+'/delete',{})
    for _ in range(30):
        rows=request('/instances/list')
        if not any(x.get('uuid')==owner['uuid'] for x in rows.values()):
            return {'status':'owned_instance_deleted_after_READY_backup','uuid':owner['uuid'],'snapshot':snapshot}
        wait(5)
    raise TimeoutError('deletion not acknowledged; retry only after checking exact UUID')
