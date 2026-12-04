#!/usr/bin/env python3
"""Pull the official 13 test clips, first 1000 frames only, out of test.tar.gz."""

from __future__ import annotations

import re
import tarfile
from pathlib import Path

SEQUENCES = {
    "ani12_new_f",
    "ani14_new_",
    "ani2",
    "anima5_s",
    "cab_e_3rd",
    "dancingroom1_3rd",
    "dancingroom1_3rd1",
    "dancingroom1_3rd2",
    "dancingroom3_3rd",
    "egobody_egocentric",
    "seminar_g110_0315_3rd",
    "seminar_g110_0315_ego1",
    "seminar_g110_0315_ego2",
}
FRAME = re.compile(r"(\d+)")
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/pointodyssey/raw/test.tar.gz"
DEST = ROOT / "data/pointodyssey/test"
MAX_FRAME = 1000


def selected(parts: tuple[str, ...]) -> bool:
    if len(parts) < 3 or parts[0] != "test" or parts[1] not in SEQUENCES:
        return False
    if len(parts) == 3 and parts[2] == "anno.npz":
        return True
    if len(parts) == 4 and parts[2] == "rgbs":
        match = FRAME.search(parts[3])
        return match is not None and int(match.group(1)) < MAX_FRAME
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
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
            count += 1
            if count % 500 == 0:
                print(f"extracted {count}", flush=True)
    for sequence in sorted(SEQUENCES):
        frames = list((DEST / sequence / "rgbs").glob("*.jpg"))
        annotation = DEST / sequence / "anno.npz"
        print(f"{sequence} frames={len(frames)} anno={annotation.is_file()}", flush=True)
        if not annotation.is_file() or len(frames) != MAX_FRAME:
            raise SystemExit(f"{sequence} has {len(frames)} frames, annotation={annotation.is_file()}")
    print(f"extracted {count} files", flush=True)


if __name__ == "__main__":
    main()
