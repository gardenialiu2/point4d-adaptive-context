#!/usr/bin/env python3
"""CPU-only legal-stage features from a completed collect_triples.py output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adaptive_point4d.triple_features import export_triple_features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--triple-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing outputs are refused')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/policy_defaults.json',
                        help='Fixed explicit untuned feature threshold/quantile configuration')
    args = parser.parse_args(argv)
    result = export_triple_features(args.triple_output, args.output, config=args.config)
    print(json.dumps({'status': result['status'], 'triple_id': result['triple_id'],
                      'export': str(args.output / 'export.json')}, indent=2))


if __name__ == '__main__':
    main()
