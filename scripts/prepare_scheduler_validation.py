#!/usr/bin/env python3
"""Freeze six-length validation candidates from completed training artifacts."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptive_point4d.scheduler_validation import LAMBDA_GRID, prepare_candidates

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--scheduler', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lambdas', type=float, nargs='+', default=LAMBDA_GRID)
    parser.add_argument('--synthetic', action='store_true', help='CPU fixtures only; cannot be research candidates')
    args = parser.parse_args()
    result = prepare_candidates(args.rows, args.scheduler, args.output, lambdas=args.lambdas, synthetic=args.synthetic)
    print(json.dumps({'status': 'prepared_no_execution', 'candidates': len(result['configs'])}))
