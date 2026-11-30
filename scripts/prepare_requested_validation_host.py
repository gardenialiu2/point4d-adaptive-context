#!/usr/bin/env python3
"""Restore and byte-check ONLY the two frozen validation inputs on a Linux host.

This prepares data; it does not rent a GPU, run tracking, select lambda, or arm
deletion. Bulk downloads are refused on the laptop. Existing input files are
never overwritten. A failed attempt retains its files and receipt for review.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

DATASET_REPOSITORY='aharley/pointodyssey'
DATASET_REVISION='4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'
ARCHIVE_FILENAME='val.tar.gz'
ARCHIVE_BYTES=20_399_261_433
ARCHIVE_SHA256='ed3dcac39968c08a220a3bf31d566d7a528d3cb0b8081b263d692e11a652d4f3'
CHECKPOINT_REVISION='1ad5ce9a54be2d69697ce5d0f08b05b5f4fdb9b9'
CHECKPOINT_BYTES=5_797_376_562
CHECKPOINT_SHA256='dacdabdd8678da9f247f6ac51aefcd1771a94af4b677166a5683b6971c4950cb'
SEQUENCES=('ani1_new_f','ani16_new_')
IMAGE_SUFFIXES={'.jpg','.jpeg','.png'}


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def verify_file(path,expected_bytes,expected_sha256):
    path=Path(path)
    if not path.is_file() or path.is_symlink():raise ValueError('Expected a regular file: '+str(path))
    if path.stat().st_size!=expected_bytes:raise ValueError('Byte count differs: '+str(path))
    actual=sha256(path)
    if actual!=expected_sha256:raise ValueError('SHA256 differs: '+str(path))
    return {'path':str(path),'bytes':expected_bytes,'sha256':actual}


def extract_validation_inputs(archive,destination):
    """Extract selected regular files, refusing traversal, links and collisions."""
    root=Path(destination).resolve()
    counts={name:{'annotations':0,'images':0} for name in SEQUENCES}
    with tarfile.open(archive,'r:gz') as tar:
        for item in tar:
            name=PurePosixPath(item.name)
            if name.is_absolute() or '..' in name.parts or '\\' in item.name:
                raise ValueError('Unsafe archive path: '+item.name)
            parts=name.parts
            selected=(len(parts)>=3 and parts[0]=='val' and parts[1] in SEQUENCES)
            if not selected:continue
            annotation=len(parts)==3 and parts[2]=='anno.npz'
            image=(len(parts)==4 and parts[2]=='rgbs' and
                   PurePosixPath(parts[3]).suffix.lower() in IMAGE_SUFFIXES)
            if item.issym() or item.islnk():raise ValueError('Archive links refused: '+item.name)
            if not(annotation or image):continue
            if not item.isfile():raise ValueError('Expected regular archived input: '+item.name)
            target=root.joinpath(*parts)
            # Parent symlinks are not allowed to redirect a selected file.
            if not target.resolve().is_relative_to(root):raise ValueError('Input escapes destination')
            if any(parent.is_symlink() for parent in target.parents if parent!=root.parent):
                raise ValueError('Input parent symlink refused')
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(item) as source,target.open('xb') as output:
                shutil.copyfileobj(source,output)
            counts[parts[1]]['annotations' if annotation else 'images']+=1
    if any(value['annotations']!=1 or value['images']==0 for value in counts.values()):
        raise ValueError('Archive did not supply both requested annotations/RGB sequences')
    return counts


def validate_frozen_inputs(declaration_path,root=ROOT):
    from adaptive_point4d.contracts import SequenceManifest
    from adaptive_point4d.inputs import load_inputs
    from adaptive_point4d.paired_runner import validate_execution_inputs
    declaration_path=Path(declaration_path).resolve()
    declaration=json.loads(declaration_path.read_text())
    if {v['sequence_id'] for v in declaration['videos']}!=set(SEQUENCES):
        raise ValueError('Only the two frozen validation sequences may enter this restore')
    results=[]
    for video in declaration['videos']:
        name=video['sequence_id'];folder=declaration_path.parent/'inputs'/name
        for filename,record in video['artifacts'].items():
            if sha256(folder/filename)!=record['sha256']:
                raise ValueError('Frozen input artifact differs: '+name+'/'+filename)
        manifest=SequenceManifest.from_dict(json.loads((folder/'sequence_manifest.json').read_text()))
        if manifest.split!='val' or manifest.manifest_version!='0.3':
            raise ValueError('Wrong validation split/contract')
        runner=json.loads((folder/'runner_manifest.json').read_text())
        bridge=runner['input_bridge']
        for filename,key in [('sequence_manifest.json','sequence_manifest_sha256'),
                             ('ground_truth.json','ground_truth_sha256')]:
            if sha256(folder/filename)!=bridge[key]:raise ValueError('Frozen bridge artifact hash differs')
        annotation=Path(root)/'dataset'/'val'/name/'anno.npz'
        annotation_hash=sha256(annotation)
        if annotation_hash!=bridge['annotation_sha256']:raise ValueError('Source annotation differs: '+name)
        images,uv,ids,frames,info=load_inputs(folder/'runner_manifest.json')
        validate_execution_inputs(images,uv,ids,frames,manifest)
        expected_count=video['frame_count']
        if len(images)!=expected_count or len(uv)!=video['query_count']:
            raise ValueError('Frozen frame/query count differs')
        for key in ('processed_images_sha256','query_uv_sha256','query_ids_sha256'):
            if info[key]!=bridge[key]:raise ValueError('Frozen RGB/query bytes differ: '+name+'/'+key)
        results.append({'sequence_id':name,'frame_count':len(images),'query_count':len(uv),
            'annotation_sha256':annotation_hash,
            **{key:info[key] for key in ('processed_images_sha256','query_uv_sha256','query_ids_sha256')}})
        del images,uv,ids,frames,info
    return results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration',type=Path,default=ROOT/'configs/requested-validation-single-pass/declaration.json')
    parser.add_argument('--archive',type=Path,help='Reuse an existing archive after exact size/SHA256 verification')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/point4d_final.pt')
    parser.add_argument('--download',action='store_true',help='Allow pinned archive/checkpoint downloads on this Linux host')
    parser.add_argument('--reuse-existing-inputs',action='store_true',help='Skip extraction; all restored inputs must still pass frozen byte hashes')
    parser.add_argument('--receipt',type=Path,default=ROOT/'outputs/validation-host-prep/receipt.json')
    args=parser.parse_args(argv)
    if platform.system()!='Linux':raise RuntimeError('Bulk preparation is Linux-host-only; do not download on the laptop')
    if args.receipt.exists():raise FileExistsError('Preserve existing preparation receipt: '+str(args.receipt))
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    receipt={'status':'started','tracking_started':False,'started_utc':datetime.now(timezone.utc).isoformat(),
        'dataset_repository':DATASET_REPOSITORY,'dataset_revision':DATASET_REVISION,
        'checkpoint_revision':CHECKPOINT_REVISION}
    try:
        # Downloads plus cache/extraction and result space must fit before network
        # transfer. Caller may reuse verified files, but retains a result reserve.
        needed=12*2**30
        if not args.checkpoint.exists():needed+=CHECKPOINT_BYTES*2
        if not args.reuse_existing_inputs:
            needed+=20*2**30
            if args.archive is None:needed+=ARCHIVE_BYTES*2
        if shutil.disk_usage(ROOT).free<needed:raise RuntimeError('Insufficient host disk before bulk preparation')
        if not args.checkpoint.exists():
            if not args.download:raise FileNotFoundError('Checkpoint absent; explicit --download required')
            subprocess.run([sys.executable,str(ROOT/'scripts/download_checkpoint.py'),
                '--revision',CHECKPOINT_REVISION,'--directory',str(args.checkpoint.parent)],check=True,cwd=ROOT)
        receipt['checkpoint']=verify_file(args.checkpoint,CHECKPOINT_BYTES,CHECKPOINT_SHA256)
        if not args.reuse_existing_inputs:
            archive=args.archive
            if archive is None:
                if not args.download:raise FileNotFoundError('Archive absent; provide --archive or explicit --download')
                from huggingface_hub import hf_hub_download
                archive=Path(hf_hub_download(DATASET_REPOSITORY,ARCHIVE_FILENAME,repo_type='dataset',
                    revision=DATASET_REVISION,local_dir=str(ROOT/'data/validation-source')))
            receipt['archive']=verify_file(archive,ARCHIVE_BYTES,ARCHIVE_SHA256)
            receipt['extracted']=extract_validation_inputs(archive,ROOT/'dataset')
        receipt['verified_inputs']=validate_frozen_inputs(args.declaration)
        receipt.update(status='verified',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        receipt.update(status='failed',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        with args.receipt.open('x') as stream:json.dump(receipt,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':receipt['status'],'videos':len(receipt['verified_inputs']),
        'tracking_started':False,'receipt':str(args.receipt)},indent=2))


if __name__=='__main__':main()
