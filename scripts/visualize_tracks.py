#!/usr/bin/env python3
"""Render saved 3D tracks/confidence and all recorded pass windows; no inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.tracking_visualization import render_saved_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Completed run directory with tracks and chunk result')
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing outputs refused')
    parser.add_argument('--max-queries', type=int, default=6, help='Deterministic ID-based subset of paths; confidence shows all queries')
    args = parser.parse_args(argv)
    receipt = render_saved_run(args.run, args.output, max_queries=args.max_queries)
    print(json.dumps({'sequence_id': receipt['sequence_id'], 'output': str(args.output),
                      'attempted_passes': len(receipt['timeline']), 'gpu_used': False}, indent=2))


if __name__ == '__main__':
    main()
