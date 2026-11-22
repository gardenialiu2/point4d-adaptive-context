#!/usr/bin/env python3
"""Freeze prepared scene identities/splits and file hashes without scoring test data."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.policy_batch import freeze_study_from_bridges


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-inputs', type=Path, nargs='+', required=True,
                        help='Bridge output directories covering all train/val/test families')
    parser.add_argument('--output', type=Path, required=True, help='New study declaration JSON')
    args = parser.parse_args(argv)
    print(json.dumps(freeze_study_from_bridges(args.prepared_inputs, args.output), indent=2))


if __name__ == '__main__':
    main()
