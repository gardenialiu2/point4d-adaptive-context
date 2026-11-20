"""Resolve an immutable hub revision, check free disk, then download the release."""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_point4d.backbone import file_sha256


def main():
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="main", help="Resolved to an immutable revision before download")
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    lock = json.loads((ROOT / "configs/upstream.json").read_text())
    info = HfApi().model_info(lock["checkpoint_repository"], revision=args.revision,
                             files_metadata=True)
    entry = next(item for item in info.siblings if item.rfilename == lock["checkpoint_file"])
    args.directory.mkdir(parents=True, exist_ok=True)
    if entry.size is None:
        raise RuntimeError("Checkpoint size unavailable; inspect disk requirements before download")
    # Allow room for cache/transfer overhead; do not assume the laptop can hold it.
    required = entry.size * 2 + 2 * 2**30
    available = shutil.disk_usage(args.directory).free
    if available < required:
        raise RuntimeError(f"Need at least {required / 2**30:.1f} GiB free; have {available / 2**30:.1f}")
    print(f"Downloading {entry.size / 2**30:.2f} GiB at revision {info.sha}", flush=True)
    path = Path(hf_hub_download(lock["checkpoint_repository"], lock["checkpoint_file"],
                              revision=info.sha, local_dir=str(args.directory)))
    record = {"repository": lock["checkpoint_repository"], "revision": info.sha,
              "filename": path.name, "sha256": file_sha256(path), "size_bytes": path.stat().st_size}
    (args.directory / "checkpoint_identity.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
