#!/usr/bin/env python3
"""Select immutable configs from audited canonical validation measurements only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.cost_objective import DEFAULT_OBJECTIVE, load_objective, select_validation_policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True, help='canonical_validation_records_v1 JSON; not raw run files')
    parser.add_argument('--objective', type=Path, default=DEFAULT_OBJECTIVE)
    parser.add_argument('--output', type=Path, required=True, help='New JSON receipt; existing files refused')
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the new output before reading inputs; even failed attempts retain a receipt.
    with args.output.open('x') as stream:
        stream.write(json.dumps({'status': 'started', 'validation_only': True}) + '\n')
    try:
        data = args.records.read_bytes()
        payload = json.loads(data)
        receipt = select_validation_policy(payload, objective=load_objective(args.objective))
        receipt['records_file_sha256'] = hashlib.sha256(data).hexdigest()
        receipt['records_file'] = str(args.records.resolve())
        receipt['objective_file_sha256'] = hashlib.sha256(args.objective.read_bytes()).hexdigest()
    except Exception as error:
        receipt = {'status': 'failed', 'validation_only': True,
                   'error_type': type(error).__name__, 'error': str(error)}
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        raise
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': receipt['status'], 'selections': receipt['selections']}, indent=2))


if __name__ == '__main__':
    main()
