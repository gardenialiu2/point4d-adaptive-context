#!/usr/bin/env python3
"""Validate a frozen study and write GPU batch commands without executing them."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.policy_batch import prepare_policy_batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory for frozen plans and commands')
    parser.add_argument('--runs-root', type=Path, required=True, help='Separate fresh directory for future remote results')
    parser.add_argument('--python', default='.venv/bin/python', help='Python command for the future GPU host')
    parser.add_argument('--order-seed', type=int, default=0)
    args = parser.parse_args(argv)
    print(json.dumps(prepare_policy_batch(args.study, args.protocol, args.candidates, args.output,
                                         args.runs_root, python_command=args.python, order_seed=args.order_seed), indent=2))


if __name__ == '__main__':
    main()
