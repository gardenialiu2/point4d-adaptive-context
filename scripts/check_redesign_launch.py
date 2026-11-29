#!/usr/bin/env python3
"""Print missing launch prerequisites and exit2 until every gate is satisfied."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from adaptive_point4d.redesign_lifecycle import launch_blockers
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
blockers=launch_blockers(json.loads(a.receipt.read_text()))
print(json.dumps({'launch_allowed':not blockers,'blockers':blockers},indent=2))
raise SystemExit(2 if blockers else 0)
