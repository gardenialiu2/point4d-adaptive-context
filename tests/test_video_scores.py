"""Video category scores are analysis labels, computed from constructed tracks."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import COORDINATE_FRAME, GROUND_TRUTH_VERSION, GroundTruth  # noqa: E402
from adaptive_point4d.video_scores import score_video, summarize_scheduler_benefit  # noqa: E402


def _truth(sequence_id: str, visible: np.ndarray, tracks: np.ndarray) -> GroundTruth:
    valid = np.ones_like(visible, dtype=bool)
    return GroundTruth(
        ground_truth_version=GROUND_TRUTH_VERSION,
        sequence_id=sequence_id,
        coordinate_frame=COORDINATE_FRAME,
        frame_ids=list(range(visible.shape[0])),
        query_ids=[f"p{index}" for index in range(visible.shape[1])],
        trajectories=tracks,
        visibility=visible,
        valid=valid,
    )


class VideoScoreTests(unittest.TestCase):
    def test_hidden_moving_point_scores_high(self) -> None:
        visible = np.array([[True], [False], [False], [True]])
        tracks = np.zeros((4, 1, 3))
        tracks[:, 0, 0] = [0.0, 1.0, 2.0, 3.0]
        score = score_video(_truth("clip", visible, tracks))
        self.assertAlmostEqual(score["occlusion_fraction"], 0.5)
        self.assertEqual(score["occlusion_bin"], "high")
        self.assertEqual(score["longest_occlusion_frames"], 2)
        self.assertAlmostEqual(score["average_hidden_run_frames"], 2.0)
        self.assertAlmostEqual(score["motion_m_per_frame"], 1.0)
        self.assertEqual(score["motion_bin"], "high")
        self.assertEqual(score["device"], "cpu")
        self.assertFalse(score["model_input"])
        self.assertNotIn("scene_type", score)

    def test_visible_still_point_scores_low(self) -> None:
        visible = np.ones((5, 2), dtype=bool)
        score = score_video(_truth("still", visible, np.zeros((5, 2, 3))))
        self.assertAlmostEqual(score["occlusion_fraction"], 0.0)
        self.assertEqual(score["occlusion_bin"], "low")
        self.assertAlmostEqual(score["motion_m_per_frame"], 0.0)
        self.assertEqual(score["motion_bin"], "low")
        self.assertAlmostEqual(score["average_hidden_run_frames"], 0.0)

    def test_average_hidden_run_is_the_mean_streak(self) -> None:
        visible = np.array([[True, True], [False, False], [False, True], [True, False], [False, False]])
        score = score_video(_truth("runs", visible, np.zeros((5, 2, 3))))
        self.assertEqual(score["longest_occlusion_frames"], 2)
        self.assertAlmostEqual(score["average_hidden_run_frames"], 1.5)

    def test_benefit_summary_groups_occlusion_and_motion(self) -> None:
        still = score_video(_truth("still", np.ones((3, 1), dtype=bool), np.zeros((3, 1, 3))))
        moving = score_video(
            _truth(
                "moving",
                np.array([[True], [False], [False]]),
                np.array([[[0.0, 0, 0]], [[1.0, 0, 0]], [[2.0, 0, 0]]]),
            )
        )
        summary = summarize_scheduler_benefit(
            [still, moving],
            [
                {"sequence_id": "still", "learned_epe": 0.4, "fixed_64_epe": 0.2},
                {"sequence_id": "moving", "learned_epe": 0.3, "fixed_64_epe": 0.8},
            ],
        )
        self.assertAlmostEqual(summary["occlusion_bin"]["low"]["mean_benefit_vs_fixed_64_m"], -0.2)
        self.assertAlmostEqual(summary["occlusion_bin"]["high"]["mean_benefit_vs_fixed_64_m"], 0.5)
        self.assertEqual(summary["motion_bin"]["high"]["n_videos"], 1)
        self.assertNotIn("scene_type", summary)

    def test_command_writes_a_score_file(self) -> None:
        ground_truth = _truth("clip", np.ones((3, 1), dtype=bool), np.zeros((3, 1, 3)))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            prepared = folder / "prepared" / "clip"
            prepared.mkdir(parents=True)
            (prepared / "ground_truth.json").write_text(json.dumps(ground_truth.to_dict()))
            output = folder / "scores.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "score_videos.py"),
                    "--ground-truth-dir",
                    str(folder / "prepared"),
                    "--out",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            saved = json.loads(output.read_text())
        self.assertEqual(saved["device"], "cpu")
        self.assertEqual(saved["videos"][0]["sequence_id"], "clip")
        self.assertEqual(saved["videos"][0]["occlusion_bin"], "low")


if __name__ == "__main__":
    unittest.main()
