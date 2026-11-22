#!/usr/bin/env python3
"""Audit actual policy/score artifacts into validation-only budget-selection records."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptive_point4d.validation_artifacts import export_validation_artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--runs-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = export_validation_artifacts(args.plan, args.runs_index, args.output)
    print(json.dumps({'status': receipt['status'], 'records': str(args.output), 'validation_only': True}))


if __name__ == '__main__':
    main()
