"""Export one completed fixed baseline into the shared Part B contract."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adaptive_point4d.baseline_export import export_fixed_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = export_fixed_result(args.run_dir, args.manifest, args.out)
    print(f"Exported {result.config_id}: {len(result.frame_ids)} frames, {len(result.query_ids)} queries")
