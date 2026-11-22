#!/usr/bin/env python3
"""CPU-only corrected-importer/RGB bridge and independent study-artifact freeze."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.input_bridge import prepare_rgb_inputs, validate_study_declaration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Verify source registration/RGB identities and write a new runner manifest')
    prepare.add_argument('--imported-dir', type=Path, required=True)
    prepare.add_argument('--rgb-dir', type=Path, required=True)
    prepare.add_argument('--annotation', type=Path, required=True)
    prepare.add_argument('--out', type=Path, required=True, help='New directory; existing paths refused')
    prepare.add_argument('--diagnostic-only', action='store_true',
                         help='Explicitly allow unverified calibration/pilot inspection; these outputs cannot enter a final study')
    validate = commands.add_parser('validate-study', help='Verify all train/val/test declarations and frozen artifact hashes')
    validate.add_argument('--study', type=Path, required=True)
    validate.add_argument('--out', type=Path, required=True, help='New JSON verification receipt')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        receipt = prepare_rgb_inputs(args.imported_dir, args.rgb_dir, args.annotation, args.out,
                                     diagnostic_only=args.diagnostic_only)
        print(json.dumps({'status': receipt['status'], 'runner_manifest': str(args.out / 'runner_manifest.json'),
                          'final_study_ready': False}, indent=2))
    else:
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        receipt = validate_study_declaration(args.study)
        text = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x') as stream:
            stream.write(text)
        print(json.dumps({'status': receipt['validation']['status'], 'receipt': str(args.out),
                          'gpu_ready': False}, indent=2))


if __name__ == '__main__':
    main()
