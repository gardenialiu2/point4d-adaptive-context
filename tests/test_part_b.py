"""Checks for the Part B contract, scorer, and policies."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    GROUND_TRUTH_VERSION,
    FeatureRecord,
    GroundTruth,
    SequenceManifest,
    candidate_end,
    load_json,
    load_paired_record,
    next_start,
    resolve_window,
    validate_split_isolation,
)
from adaptive_point4d.data import (  # noqa: E402
    build_branch,
    build_fixed_result,
    build_ground_truth,
    build_manifest,
    build_paired_record,
    fixed_windows,
    paired_windows,
    write_example,
)
from adaptive_point4d.features import extract_confidence_features  # noqa: E402
from adaptive_point4d.metrics import label_paired_record, score_prediction  # noqa: E402
from adaptive_point4d.policies import decide  # noqa: E402


class SchedulingContractTest(unittest.TestCase):
    def test_boundary_after_frame_47_matches_the_plan(self) -> None:
        start = next_start(47)
        self.assertEqual(start, 40)
        self.assertEqual(candidate_end(start, 48), 87)
        self.assertEqual(candidate_end(start, 64), 103)

    def test_a_short_final_window_is_explicit(self) -> None:
        end, length, terminal = resolve_window(80, 48, 103)
        self.assertEqual((end, length, terminal), (103, 24, True))

    def test_fixed_and_paired_windows_cover_the_clip(self) -> None:
        fixed = fixed_windows(103, 48)
        self.assertEqual((fixed[0].start, fixed[0].end), (0, 47))
        self.assertTrue(fixed[-1].terminal)
        self.assertEqual(fixed[-1].end, 103)
        paired = paired_windows(47, 48, 103)
        self.assertEqual(paired[0].role, "candidate")
        self.assertEqual((paired[0].start, paired[0].end), (40, 87))
        self.assertEqual(paired[-1].end, 103)
        long_branch = paired_windows(47, 64, 103)
        self.assertEqual((long_branch[0].start, long_branch[0].end), (40, 103))
        self.assertEqual(len(long_branch), 1)

    def test_related_scenes_stay_in_one_split(self) -> None:
        first = build_manifest()
        second = SequenceManifest.from_dict(first.to_dict())
        second.split = "test"
        with self.assertRaises(ValueError):
            validate_split_isolation([first, second])
        second.split = "train"
        validate_split_isolation([first, second])

    def test_manifest_round_trip(self) -> None:
        manifest = SequenceManifest.from_dict(build_manifest().to_dict())
        self.assertEqual(manifest.queries[0].query_id, "p0")
        self.assertEqual(manifest.overlap, 8)


class MetricTest(unittest.TestCase):
    def test_one_scale_removes_a_uniform_stretch(self) -> None:
        frames = [0, 1, 2, 3]
        ground_truth = _single_query_truth(frames, z=2.0)
        prediction = ground_truth.trajectories * 2.0
        summary = score_prediction(prediction, frames, ground_truth, frames, ["p0"])
        self.assertTrue(summary.scale_defined)
        self.assertAlmostEqual(summary.scale, 0.5)
        self.assertIsNotNone(summary.epe)
        self.assertAlmostEqual(summary.epe, 0.0, places=6)

    def test_a_missing_prediction_stays_in_the_denominator(self) -> None:
        frames = [0, 1]
        ground_truth = _single_query_truth(frames, z=2.0)
        prediction = ground_truth.trajectories[:1].copy()
        summary = score_prediction(prediction, [0], ground_truth, frames, ["p0"])
        self.assertEqual(summary.n_valid, 2)
        self.assertEqual(summary.n_missing_pred, 1)
        self.assertIsNotNone(summary.epe)
        self.assertAlmostEqual(summary.epe, 0.0, places=6)
        self.assertAlmostEqual(summary.apd_percent["0.1"] or -1.0, 50.0)
        self.assertAlmostEqual(summary.survival["0.1"] or -1.0, 0.5)

    def test_paired_48_is_worse_after_reappearance(self) -> None:
        ground_truth = build_ground_truth()
        paired = build_paired_record(
            build_branch(48, drift_after_reappearance=True),
            build_branch(64, drift_after_reappearance=False),
        )
        label, score_48, score_64 = label_paired_record(paired, ground_truth, "train")
        self.assertEqual(score_48.n_valid, score_64.n_valid)
        self.assertIsNotNone(label.error_64)
        self.assertAlmostEqual(label.error_64, 0.0, places=6)
        self.assertIsNotNone(label.error_48)
        self.assertGreater(label.error_48, 0.01)
        self.assertIsNotNone(label.benefit)
        self.assertGreater(label.benefit, 0.0)
        self.assertEqual(label.hindsight_choice, "64")
        self.assertTrue(label.hindsight_is_diagnostic)
        self.assertEqual(score_64.occlusion_bins["9-32"]["n_queries"], 1)
        self.assertEqual(score_64.occlusion_bins["0"]["n_queries"], 1)
        self.assertEqual(score_64.n_reappearance_events, 8)
        self.assertIsNotNone(score_64.post_reappearance_epe)
        self.assertAlmostEqual(score_64.post_reappearance_epe, 0.0, places=6)
        self.assertIsNotNone(score_48.post_reappearance_epe)
        self.assertGreater(score_48.post_reappearance_epe, 0.2)

    def test_fixed_exports_validate(self) -> None:
        for length in (48, 64):
            result = build_fixed_result(length, drift_after_reappearance=False)
            reloaded = type(result).from_dict(result.to_dict())
            self.assertEqual(reloaded.length, length)
            self.assertEqual(reloaded.frame_ids[-1], 103)


class PolicyTest(unittest.TestCase):
    def test_fixed_policies_choose_before_inference(self) -> None:
        short = decide(
            "fixed_48",
            sequence_id="box_reappear_v1",
            state_id="state-after-frame-47",
            availability="previous_accepted",
        )
        long = decide(
            "fixed_64",
            sequence_id="box_reappear_v1",
            state_id="state-after-frame-47",
            availability="previous_accepted",
        )
        self.assertEqual(short.action, 48)
        self.assertEqual(long.action, 64)
        with self.assertRaises(ValueError):
            decide(
                "fixed_48",
                sequence_id="box_reappear_v1",
                state_id="state-after-frame-47",
                availability="standard_pass",
            )

    def test_low_confidence_selects_the_longer_chunk(self) -> None:
        result = build_branch(48, drift_after_reappearance=False)
        result.confidence[:] = 0.2
        direct = decide(
            "confidence_direct",
            sequence_id=result.sequence_id,
            state_id=result.state_id,
            availability="previous_accepted",
            result=result,
        )
        extend = decide(
            "confidence_extend",
            sequence_id=result.sequence_id,
            state_id=result.state_id,
            availability="standard_pass",
            result=result,
        )
        self.assertEqual(direct.action, 64)
        self.assertEqual(extend.action, "extend")

        result.confidence[:] = 0.9
        direct = decide(
            "confidence_direct",
            sequence_id=result.sequence_id,
            state_id=result.state_id,
            availability="previous_accepted",
            result=result,
        )
        extend = decide(
            "confidence_extend",
            sequence_id=result.sequence_id,
            state_id=result.state_id,
            availability="standard_pass",
            result=result,
        )
        self.assertEqual(direct.action, 48)
        self.assertEqual(extend.action, "accept")

    def test_features_reject_ground_truth(self) -> None:
        result = build_branch(48, drift_after_reappearance=False)
        features = extract_confidence_features(result, "previous_accepted")
        self.assertFalse(features.missing)
        with self.assertRaises(ValueError):
            FeatureRecord.from_dict({**features.to_dict(), "ground_truth": [0.0]})
        with self.assertRaises(ValueError):
            FeatureRecord.from_dict({**features.to_dict(), "benefit": 0.1})

    def test_random_policies_repeat_with_the_same_seed(self) -> None:
        kwargs = {
            "sequence_id": "box_reappear_v1",
            "state_id": "state-after-frame-47",
            "availability": "previous_accepted",
            "seed": 0,
        }
        first = decide("random_direct", **kwargs)
        second = decide("random_direct", **kwargs)
        self.assertEqual(first.action, second.action)
        self.assertIn(first.action, (48, 64))

    def test_fixture_files_load_and_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_example(directory)
            folder = Path(directory)
            paired = load_paired_record(folder / "paired_record.json")
            self.assertEqual(paired.branch_48.length, 48)
            self.assertEqual(paired.branch_64.length, 64)
            self.assertEqual(paired.branch_48.input_state_id, paired.branch_64.input_state_id)
            reloaded = GroundTruth.from_dict(load_json(folder / "ground_truth.json"))
            self.assertEqual(reloaded.visibility[70:91, 1].tolist(), [False] * 21)
            label, _, _ = label_paired_record(paired, reloaded, "train")
            self.assertEqual(label.hindsight_choice, "64")


class PointOdysseyImportTest(unittest.TestCase):
    def test_visibility_duration_does_not_claim_a_chunk_action(self) -> None:
        frames = 80
        points = 3
        trajectories = np.zeros((frames, points, 3), dtype=float)
        for frame in range(frames):
            trajectories[frame, 0] = (0.0, 0.0, 2.0)
            trajectories[frame, 1] = (0.05 * frame, 0.0, 2.0)
            trajectories[frame, 2] = (0.0, 0.02 * frame, 2.0)
        visibility = np.ones((frames, points), dtype=bool)
        visibility[10:55, 1] = False
        valid = np.ones_like(visibility)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            np.savez(
                folder / "annotations.npz",
                trajs_3d=trajectories,
                visibilities=visibility,
                valids=valid,
                trajs_2d=np.broadcast_to(np.array([[20., 30.], [50., 60.], [80., 90.]]), (frames, points, 2)),
            )
            from adaptive_point4d.pointodyssey import write_manifest_dir

            write_manifest_dir(
                folder / "annotations.npz",
                folder / "out",
                sequence_id="sample_clip",
                scene_family_id="sample_clip",
                split="train",
                max_frames=80,
                source_coordinates="frame0_camera",
                source_image_hw=(294, 518),
            )
            note = load_json(folder / "out" / "occlusion_note.json")
            manifest = load_json(folder / "out" / "sequence_manifest.json")
        self.assertEqual(note["longest_occlusion_frames"], 45)
        self.assertEqual(note["condition"], "mixed_natural_occlusions")
        self.assertEqual(manifest["condition"], "mixed_natural_occlusions")
        self.assertNotIn("p0", [query["query_id"] for query in manifest["queries"]])


def _single_query_truth(frames: list[int], z: float) -> GroundTruth:
    trajectories = np.zeros((len(frames), 1, 3), dtype=float)
    trajectories[:, 0, 2] = z
    return GroundTruth(
        ground_truth_version=GROUND_TRUTH_VERSION,
        sequence_id="unit",
        coordinate_frame="frame0_camera",
        frame_ids=list(frames),
        query_ids=["p0"],
        trajectories=trajectories,
        visibility=np.ones((len(frames), 1), dtype=bool),
        valid=np.ones((len(frames), 1), dtype=bool),
    )


if __name__ == "__main__":
    unittest.main()
