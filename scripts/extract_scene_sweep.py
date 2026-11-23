#!/usr/bin/env python3
"""Extract only frozen scenes' annotations, metadata and declared RGB prefixes."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tarfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--frames',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    selected=json.loads(args.selection.read_text())['scenes']
    names={s['source_sequence'] for s in selected}
    if len(names)!=5: raise ValueError('Exactly five distinct scenes required')
    args.output.mkdir(parents=True,exist_ok=False)
    counts={name:0 for name in names}
    with tarfile.open(args.archive,'r|gz') as tar:
        for item in tar:
            parts=Path(item.name).parts
            if (not item.isfile() or Path(item.name).is_absolute() or '..' in parts
                    or len(parts)<3 or parts[1] not in names): continue
            wanted=len(parts)==3 and parts[2] in ('anno.npz','scene_info.json')
            if len(parts)==4 and parts[2]=='rgbs':
                match=re.fullmatch(r'rgb_(\d+)\.(jpg|jpeg|png)',parts[3])
                wanted=bool(match and int(match.group(1))<args.frames)
            if not wanted: continue
            target=args.output.joinpath(*parts[1:]);target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(item) as src,target.open('xb') as dst: shutil.copyfileobj(src,dst)
            if len(parts)==4: counts[parts[1]]+=1
    if any(n!=args.frames for n in counts.values()): raise ValueError(f'Incomplete RGB prefixes: {counts}')
    print(json.dumps({'extracted_rgb_counts':counts}),flush=True)


if __name__=='__main__': main()
