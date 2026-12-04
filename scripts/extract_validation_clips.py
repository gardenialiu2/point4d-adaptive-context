#!/usr/bin/env python3
"""Pull five validation clips, and only their first 200 frames, out of val.tar.gz."""

from __future__ import annotations

import re
import tarfile
from pathlib import Path

SEQUENCES = {
    "ani10_new_f",
    "cnb_dlab_0215_ego2",
    "egobody_3rd",
    "r1_new_",
    "scene_d78_3rd",
}
FRAME = re.compile(r"(\d+)")
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/pointodyssey/raw/val.tar.gz"
DEST = ROOT / "data/pointodyssey/val"


def selected(parts: tuple[str, ...]) -> bool:
    if len(parts) < 3 or parts[0] != "val" or parts[1] not in SEQUENCES:
        return False
    if len(parts) == 3 and parts[2] == "anno.npz":
        return True
    if len(parts) == 4 and parts[2] == "rgbs":
        match = FRAME.search(parts[3])
        return match is not None and int(match.group(1)) < 200
    return False


def main() -> None:
    count = 0
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        for item in archive:
            parts = Path(item.name).parts
            if not item.isfile() or not selected(parts):
                continue
            target = DEST.joinpath(*parts[1:])
            if target.exists():
                count += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(item)
            if source is None:
                raise RuntimeError(f"missing member {item.name}")
            with source, target.open("wb") as output:
                output.write(source.read())
            count += 1
    for sequence in sorted(SEQUENCES):
        frames = list((DEST / sequence / "rgbs").glob("*.jpg"))
        annotation = DEST / sequence / "anno.npz"
        if not annotation.is_file() or len(frames) != 200:
            raise SystemExit(f"{sequence} has {len(frames)} frames, annotation={annotation.is_file()}")
    print(f"extracted {count} files", flush=True)


if __name__ == "__main__":
    main()
