"""Checksummed, credential-free boundary bundles and off-host acknowledgements."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import time


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path=Path(path); temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def publish_bundle(folder, job, spool, *, rows=None, log=None):
    """Package raw attempts/state/costs and selected input contracts, never RGB/weights/keys."""
    folder=Path(folder).resolve();spool=Path(spool).resolve();spool.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256(json.dumps({'output':str(folder),'inputs':job['input_hashes']},sort_keys=True).encode()).hexdigest()[:24]
    files={}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink(): raise ValueError('backup refuses symlinks')
        if path.is_file():
            if path.suffix not in ('.json','.jsonl','.npz'): raise ValueError('unexpected boundary artifact')
            files['boundary/'+str(path.relative_to(folder))]=path
    for key in ('input_manifest','sequence_manifest','ground_truth'):
        path=Path(job[key]).resolve()
        if digest(path)!=job['input_hashes'][key]: raise ValueError('frozen backup input changed')
        files['inputs/'+key+'.json']=path
    for name,path in [('rows.json',rows),('execution.log',log)]:
        if path is not None and Path(path).is_file():files[name]=Path(path).resolve()
    manifest={'format':'point4d-boundary-backup-v1','job_id':identity,'job':job,
              'created_utc':datetime.now(timezone.utc).isoformat(),
              'files':{name:{'sha256':digest(path),'bytes':path.stat().st_size,'original_path':str(path)} for name,path in files.items()}}
    archive=spool/(identity+'.tar.gz');ready=spool/(identity+'.ready.json')
    if archive.exists() or ready.exists():raise FileExistsError('backup bundle already exists')
    temporary=archive.with_suffix('.partial')
    with tarfile.open(temporary,'w:gz',compresslevel=1) as tar:
        data=json.dumps(manifest,sort_keys=True).encode();info=tarfile.TarInfo('bundle.json');info.size=len(data)
        tar.addfile(info,io.BytesIO(data))
        for name,path in files.items():tar.add(path,arcname=name,recursive=False)
    temporary.replace(archive)
    receipt={'job_id':identity,'archive':str(archive),'sha256':digest(archive),'bytes':archive.stat().st_size}
    atomic_json(ready,receipt)
    return receipt


def verify_bundle(path, expected_sha256):
    """Stream-check every archived file without extracting or trusting archive paths."""
    if digest(path)!=expected_sha256:raise ValueError('archive checksum mismatch')
    with tarfile.open(path,'r|gz') as tar:
        members=iter(tar)
        first=next(members)
        if first.name!='bundle.json' or not first.isfile() or first.size>4*1024*1024:raise ValueError('invalid bundle manifest')
        manifest=json.load(tar.extractfile(first));expected=manifest['files'];seen=set()
        if manifest.get('format')!='point4d-boundary-backup-v1':raise ValueError('unknown backup format')
        for entry in members:
            name=entry.name;p=PurePosixPath(name)
            if not entry.isfile() or p.is_absolute() or '..' in p.parts or name in seen or name not in expected:raise ValueError('unsafe or unexpected archive member')
            record=expected[name]
            if entry.size!=record['bytes']:raise ValueError('member size mismatch')
            h=hashlib.sha256()
            with tar.extractfile(entry) as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            if h.hexdigest()!=record['sha256']:raise ValueError('member checksum mismatch')
            seen.add(name)
        if seen!=set(expected):raise ValueError('missing archived artifacts')
    return manifest


def wait_for_backup(receipt, spool, timeout=900):
    """A worker must receive proof of a verified off-host copy before continuing."""
    ack=Path(spool)/'acks'/(receipt['job_id']+'.json');deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if ack.exists():
            value=json.loads(ack.read_text())
            if (value.get('verified_sha256')!=receipt['sha256'] or value.get('bytes')!=receipt['bytes']
                    or value.get('job_id')!=receipt['job_id'] or value.get('storage')!='local_verified'):
                raise ValueError('invalid off-host backup acknowledgement')
            return value
        time.sleep(min(2,max(0,deadline-time.monotonic())))
    raise TimeoutError('off-host backup was not acknowledged; no next boundary may start')


def restore_bundle(path, expected_sha256, destination):
    """Restore verified artifacts into a new directory, never original absolute paths.

    Dataset pixels and weights must be prepared independently. The restored job
    manifest retains original provenance; callers must explicitly remap paths.
    """
    manifest=verify_bundle(path,expected_sha256)
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    with tarfile.open(path,'r:gz') as tar:
        for entry in tar:
            target=destination/entry.name
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(entry) as source,target.open('xb') as output:
                for block in iter(lambda:source.read(1024*1024),b''):
                    output.write(block)
    return manifest
