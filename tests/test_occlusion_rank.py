"""Occlusion ranking uses annotation visibility, not a scheduler feature."""

import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "score_occlusion",
    Path(__file__).parents[1] / "scripts" / "score_occlusion.py",
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
rank_clips = _MODULE.rank_clips
score_annotation = _MODULE.score_annotation


def _write(path: Path, visible: np.ndarray, valid: np.ndarray) -> None:
    path.parent.mkdir(parents=True)
    frames, points = visible.shape
    np.savez(
        path,
        trajs_3d=np.zeros((frames, points, 3)),
        trajs_2d=np.zeros((frames, points, 2)),
        visibilities=visible,
        valids=valid,
    )


def test_more_occluded_clip_ranks_first(tmp_path: Path) -> None:
    open_clip = np.ones((10, 2), dtype=bool)
    hidden = np.ones((10, 2), dtype=bool)
    hidden[:8, :] = False
    valid = np.ones((10, 2), dtype=bool)
    _write(tmp_path / "open_clip" / "anno.npz", open_clip, valid)
    _write(tmp_path / "hidden_clip" / "anno.npz", hidden, valid)
    ranked = rank_clips(
        [
            score_annotation(tmp_path / "open_clip" / "anno.npz"),
            score_annotation(tmp_path / "hidden_clip" / "anno.npz"),
        ]
    )
    assert [row["sequence_id"] for row in ranked] == ["hidden_clip", "open_clip"]
    assert ranked[0]["median_occlusion_fraction"] == 0.8
    assert ranked[0]["median_longest_occlusion_frames"] == 8
