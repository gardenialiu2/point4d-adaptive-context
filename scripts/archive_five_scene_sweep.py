#!/usr/bin/env python3
"""Archive experiment outputs and provenance, excluding source data and weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    files = set()
    for folder in ('outputs/five-scene-sweep', 'outputs/five-scene-spatial-sweep',
                   'outputs/five-scene-setup', 'scripts', 'tests', 'docs',
                   'src/adaptive_point4d', 'configs'):
        for p in (root / folder).rglob('*'):
            if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts:
                if p.suffix in {'.json', '.log', '.txt', '.md', '.py', '.sh', '.npz', '.yaml', '.toml'}:
                    files.add(p)
    allowed_metadata = {'cohort.json', 'freeze-receipt.json', 'input_bridge.json',
                        'runner_manifest.json', 'sequence_manifest.json', 'occlusion_note.json'}
    for folder in (root / 'data/prepared').glob('five-scene*'):
        files.update(p for p in folder.rglob('*.json')
                     if p.name in allowed_metadata and p.is_file() and not p.is_symlink())
    for p in files:
        if p.suffix == '.npz' and not p.name.startswith('tracks-'):
            raise ValueError(f'Unexpected data payload: {p}')
        if p.name in {'ground_truth.json', 'anno.npz'}:
            raise ValueError(f'Forbidden source data: {p}')
    # Require terminal launch state, so a successful archive never implies a live snapshot.
    launch = json.loads((root / 'outputs/five-scene-spatial-sweep/launch.json').read_text())
    if launch['status'] == 'running':
        raise ValueError('Wait for the experiment to finish before final backup')
    hashes = {str(p.relative_to(root)): digest(p) for p in sorted(files)}
    manifest = root / 'outputs/five-scene-backup-manifest.json'
    if manifest.exists():
        raise FileExistsError(manifest)
    manifest.write_text(json.dumps(hashes, indent=2) + '\n')
    with tarfile.open(args.output, 'w:gz') as archive:
        for p in sorted(files | {manifest}):
            archive.add(p, arcname=str(p.relative_to(root)), recursive=False)
    print(json.dumps({'archive': str(args.output), 'sha256': digest(args.output),
                      'bytes': args.output.stat().st_size, 'payload_files': len(files)}))


if __name__ == '__main__':
    main()
