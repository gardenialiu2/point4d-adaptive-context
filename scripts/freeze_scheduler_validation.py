#!/usr/bin/env python3
"""Freeze deployment settings only after raw validation rollout auditing."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptive_point4d.scheduler_validation import freeze_validation_selection

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--runs-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_validation_selection(args.plan, args.runs_index, args.output), indent=2))
