#!/usr/bin/env python3
"""Download pinned validation archive and inventory it on the remote host only."""
from pathlib import Path
import hashlib
import json
import platform
import shutil
import tarfile


def main():
    if platform.system() != 'Linux':
        raise RuntimeError('Download only on the authorized Linux data/GPU host')
    from huggingface_hub import HfApi, hf_hub_download
    revision = '4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'
    info = HfApi().dataset_info('aharley/pointodyssey', revision=revision, files_metadata=True)
    entry = next(x for x in info.siblings if x.rfilename == 'val.tar.gz')
    assert entry.size and entry.size < 30 * 2**30
    assert shutil.disk_usage('.').free > entry.size * 2 + 10 * 2**30
    archive = Path(hf_hub_download('aharley/pointodyssey', 'val.tar.gz', repo_type='dataset',
                                  revision=revision, local_dir='data/five-scene/raw'))
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''): digest.update(block)
    expected = getattr(entry.lfs, 'sha256', None)
    assert expected and digest.hexdigest() == expected
    out = Path('outputs/five-scene-setup')
    (out / 'dataset-identity.json').write_text(json.dumps({'repository':'aharley/pointodyssey',
        'revision':info.sha, 'file':'val.tar.gz', 'bytes':entry.size, 'sha256':digest.hexdigest()},indent=2)+'\n')
    inventory = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for item in tar:
            parts = Path(item.name).parts
            if not item.isfile() or len(parts) < 3 or '..' in parts or Path(item.name).is_absolute(): continue
            scene = '/'.join(parts[:2])
            row = inventory.setdefault(scene, {'archive_prefix':scene, 'rgb_count':0, 'annotation_bytes':None})
            if len(parts) == 4 and parts[2] == 'rgbs': row['rgb_count'] += 1
            if len(parts) == 3 and parts[2] == 'anno.npz': row['annotation_bytes'] = item.size
            if (len(parts)==3 and parts[2]=='scene_info.json') or (len(parts)==4 and parts[2:] == ('rgbs','rgb_00000.jpg')):
                destination = Path('data/five-scene/discovery').joinpath(*parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(item) as src, destination.open('xb') as dst: shutil.copyfileobj(src,dst)
                if parts[-1] == 'scene_info.json': row['scene_info'] = str(destination)
    (out / 'inventory.json').write_text(json.dumps(list(inventory.values()),indent=2)+'\n')
    print(json.dumps(list(inventory.values()),indent=2),flush=True)


if __name__ == '__main__':
    main()
