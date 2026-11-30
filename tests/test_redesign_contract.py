"""Locks for the scheduler redesign: windows, features, cost, occlusion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.cost_chooser import (  # noqa: E402
    MEMORY_LIMIT_GIB,
    MEMORY_PENALTY_GRID,
    RUNTIME_PENALTY_GRID,
    choose_with_cost,
)
from adaptive_point4d.feature_contract import FeatureContractError, validate_row  # noqa: E402
from adaptive_point4d.occlusion_contract import (  # noqa: E402
    candidate_includes_reappearance,
    duration_bin,
    post_reappearance_frames,
    unique_reappearances,
)
from adaptive_point4d.scheduler import (  # noqa: E402
    LENGTHS,
    SchedulerError,
    feature_matrix,
    train_payload,
    choose_length,
)
from adaptive_point4d.scoring_targets import golden_example, scoring_windows  # noqa: E402


def _measured_chunk(length: int = 48) -> dict:
    return {
        "confidence_median": 0.4,
        "confidence_lower_quantile": 0.2,
        "low_confidence_fraction": 0.3,
        "median_speed_m": 0.01,
        "confidence_drop": 0.05,
        "overlap_disagreement_m": 0.02,
        "chosen_length": length,
        "source": {"source_start": 0},
    }


class ScoringTargetTests(unittest.TestCase):
    def test_pilot_boundary_matches_the_delayed_and_all_new_windows(self) -> None:
        windows = scoring_windows(167, 999)
        self.assertEqual((windows["all_new"]["start"], windows["all_new"]["end"]), (168, 999))
        self.assertEqual((windows["delayed"]["start"], windows["delayed"]["end"]), (288, 999))

    def test_delayed_window_past_the_endpoint_is_unscorable(self) -> None:
        windows = scoring_windows(807, 821)
        self.assertFalse(windows["delayed"]["scorable"])
        self.assertTrue(windows["all_new"]["scorable"])

    def test_golden_example_locks_missing_predictions(self) -> None:
        report = golden_example()
        self.assertEqual(report["pilot_boundary"]["all_new"], [168, 999])
        self.assertEqual(report["pilot_boundary"]["delayed"], [288, 999])
        missing = report["missing_prediction"]
        self.assertEqual(missing["epe"], 0.0)
        self.assertEqual(missing["n_valid"], 4)
        self.assertEqual(missing["n_missing_pred"], 1)
        self.assertEqual(missing["apd_0.1"], 75.0)
        self.assertEqual(missing["scale"], 1.0)


class FeatureContractTests(unittest.TestCase):
    def test_a_missing_motion_feature_is_not_filled_with_zero(self) -> None:
        row = _measured_chunk()
        row["median_speed_m"] = None
        with self.assertRaises(SchedulerError):
            feature_matrix([row], history=False, require_measured=True)

    def test_history_must_be_oldest_first_and_carry_a_length(self) -> None:
        row = _measured_chunk()
        older = _measured_chunk(48)
        newer = _measured_chunk(32)
        older["source"] = {"source_start": 40}
        newer["source"] = {"source_start": 0}
        row["previous_chunks"] = [older, newer]
        with self.assertRaises(FeatureContractError):
            validate_row(row)
        newer["source"] = {"source_start": 80}
        validate_row(row)


class CostChooserTests(unittest.TestCase):
    def test_grids_and_memory_limit_are_declared(self) -> None:
        self.assertEqual(MEMORY_PENALTY_GRID, (0.0, 0.001, 0.01, 0.05, 0.1))
        self.assertEqual(RUNTIME_PENALTY_GRID, (0.0, 0.01, 0.05, 0.1, 0.5))
        self.assertEqual(MEMORY_LIMIT_GIB, 80.0)

    def test_memory_limit_removes_a_long_chunk_before_the_penalty(self) -> None:
        predicted = np.array([1.0, 1.0, 0.1, 1.0, 1.0, 0.0])
        memory = np.array([10.0, 12.0, 18.0, 22.0, 26.0, 40.0])
        row = {"memory_gib": {str(length): float(value) for length, value in zip(LENGTHS, memory)}}
        chosen = choose_with_cost(
            predicted,
            row,
            cost="zero",
            memory_gib=memory,
            memory_limit_gib=30.0,
        )
        self.assertEqual(chosen, 64)

    def test_runtime_penalty_can_prefer_the_shorter_chunk(self) -> None:
        predicted = np.array([1.0, 0.2, 0.2, 0.2, 0.2, 0.0])
        row = {"runtime_table_s": {str(length): float(length) for length in LENGTHS}}
        chosen = choose_with_cost(
            predicted,
            row,
            cost="runtime_table",
            penalty=0.01,
            memory_gib=np.ones(len(LENGTHS)),
        )
        self.assertEqual(chosen, 48)

    def test_choose_length_accepts_a_zero_cost(self) -> None:
        rows = []
        for index, best in enumerate((32, 128, 32, 128, 32)):
            row = _measured_chunk()
            row["split"] = "train" if index < 3 else "val"
            row["sequence_id"] = f"clip-{index}"
            row["confidence_median"] = 0.2 if best == 32 else 0.8
            row["previous_chunks"] = []
            for length in LENGTHS:
                row[f"error_{length}"] = 0.1 if length == best else 1.0
            rows.append(row)
        saved = train_payload(
            {"measured": True, "rows": rows},
            penalty=0.0,
            allow_constant_label=True,
            steps=5,
            seed=0,
        )["previous_accepted"]
        self.assertEqual(choose_length(saved, rows[0], "linear", cost="zero"), 32)


class OcclusionContractTests(unittest.TestCase):
    def test_duration_bins_follow_the_redesign_cuts(self) -> None:
        self.assertEqual(
            [duration_bin(value) for value in (0, 1, 32, 33, 64, 65, 128, 129)],
            ["0", "1-32", "1-32", "33-64", "33-64", "65-128", "65-128", ">128"],
        )

    def test_one_reappearance_is_one_event_and_eight_scored_frames(self) -> None:
        visible = np.array([[True, False, False, False, True, True]]).T
        valid = np.ones_like(visible, dtype=bool)
        events = unique_reappearances([0, 1, 2, 3, 4, 5], visible, valid)
        self.assertEqual(events, [(0, 4)])
        self.assertEqual(post_reappearance_frames(4), [4, 5, 6, 7, 8, 9, 10, 11])
        self.assertFalse(candidate_includes_reappearance(0, 3, 4))
        self.assertTrue(candidate_includes_reappearance(0, 63, 4))


if __name__ == "__main__":
    unittest.main()
