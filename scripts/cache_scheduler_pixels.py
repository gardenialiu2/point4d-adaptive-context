#!/usr/bin/env python3
"""Cache exactly the prepared model pixels as lossless PNGs; no inference."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.collection_backup import atomic_json,digest


def cache_pixels(manifest_path, destination):
    manifest_path=Path(manifest_path).resolve();destination=Path(destination).resolve()
    spec=json.loads(manifest_path.read_text())
    if spec.get('processed_pixel_cache'):raise ValueError('already cached')
    if spec.get('start_frame',0)!=0 or spec.get('frame_step',1)!=1:
        raise ValueError('pixel cache currently requires a consecutive frame0 prefix')
    bridge=spec.get('input_bridge',{})
    if bridge.get('projection_status')!='passed' or not bridge.get('processed_images_sha256'):
        raise ValueError('verified prepared pixels required')
    images,_,_,frames,info=load_inputs(manifest_path)
    source=(manifest_path.parent/spec['input']).resolve()
    if not source.is_dir():raise ValueError('directory input required')
    if source==destination or source in destination.parents:raise ValueError('cache must be separate from source')
    destination.mkdir(parents=True,exist_ok=False)
    original=[]
    for p in sorted(source.iterdir()):
        if p.is_file():original.append({'name':p.name,'bytes':p.stat().st_size,'sha256':digest(p)})
    # load_inputs has already checked the original prepared hash before writing.
    for frame,rgb in zip(frames,images):
        if shutil.disk_usage(destination).free < rgb.nbytes+3*1024**3:raise RuntimeError('cache disk reserve')
        if not cv2.imwrite(str(destination/f'rgb_{int(frame):05d}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise IOError('failed to write lossless pixel cache')
    del images
    staged=dict(spec)
    staged['processed_pixel_cache']={'format':'lossless_png_of_prepared_rgb_v1','original_input':spec['input'],
        'original_source_path':str(source),'original_source_files':original,
        'processed_images_sha256':info['processed_images_sha256'],'source_frame_ids':frames.tolist(),
        'opencv_version':cv2.__version__,'original_runner_manifest_sha256':digest(manifest_path)}
    staged['input']=os.path.relpath(destination,manifest_path.parent)
    candidate=manifest_path.with_name('cached_runner_manifest.json')
    if candidate.exists():raise FileExistsError(candidate)
    atomic_json(candidate,staged)
    # Verify a complete decode/resize roundtrip using the actual inference loader.
    *_,roundtrip=load_inputs(candidate)
    if any(roundtrip[key]!=info[key] for key in ('processed_images_sha256','query_uv_sha256','query_ids_sha256')):
        raise ValueError('lossless cache changed inference inputs')
    return candidate


def activate_cache(manifest_path, candidate, *, release_source=False):
    manifest_path=Path(manifest_path).resolve();candidate=Path(candidate).resolve()
    staged=json.loads(candidate.read_text());provenance=staged['processed_pixel_cache']
    if digest(manifest_path)!=provenance['original_runner_manifest_sha256']:
        raise ValueError('original manifest changed before cache activation')
    load_inputs(candidate)
    source=Path(provenance['original_source_path'])
    if release_source:
        expected={item['name'] for item in provenance['original_source_files']}
        if {p.name for p in source.iterdir()}!=expected:raise ValueError('source directory changed')
        for item in provenance['original_source_files']:
            p=source/item['name']
            if p.is_symlink() or digest(p)!=item['sha256']:raise ValueError('original source changed')
    original=manifest_path.with_name('original_runner_manifest.json')
    with original.open('xb') as f:f.write(manifest_path.read_bytes())
    atomic_json(manifest_path,staged)
    receipt=manifest_path.parent/'input_bridge.json'
    if receipt.exists():
        data=json.loads(receipt.read_text())
        with receipt.with_name('original_input_bridge.json').open('xb') as f:f.write(receipt.read_bytes())
        data['runner_manifest_sha256']=digest(manifest_path)
        data['processed_pixel_cache']={k:v for k,v in provenance.items() if k!='original_source_files'}
        atomic_json(receipt,data)
    if release_source:
        for item in provenance['original_source_files']:(source/item['name']).unlink()
        source.rmdir()
    return manifest_path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(cache_pixels(a.manifest,a.out))
