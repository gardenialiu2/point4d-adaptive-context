#!/usr/bin/env python3
"""Export audited training rows; failures remain explicit and return exit 2."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptive_point4d.scheduler_labels import export_labels

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--synthetic', action='store_true', help='CPU fixtures only; measured is always false')
    args = parser.parse_args()
    payload = export_labels(json.loads(args.declaration.read_text()), synthetic=args.synthetic)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')
    raise SystemExit(2 if payload['failures'] else 0)
