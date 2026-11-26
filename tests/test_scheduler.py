"""CPU checks for the six-length schedulers. The rows are constructed."""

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

from adaptive_point4d.scheduler import (  # noqa: E402
    LEGACY_FEATURES,
    SchedulerError,
    choose_from_prediction,
    choose_length,
    feature_matrix,
    feature_names_for_model,
    fit_weighted_log_linear,
    hindsight_lengths,
    load_scheduler,
    row_memory,
    target_matrix,
    train_payload,
    LinearErrorModel,
)


def _row(
    median: float,
    error_32: float,
    error_48: float,
    error_64: float,
    split: str = "train",
    previous: dict | None = None,
    sequence_id: str = "clip",
    boundary_index: int = 1,
) -> dict:
    return {
        "sequence_id": sequence_id,
        "split": split,
        "boundary_index": boundary_index,
        "availability": "previous_accepted",
        "confidence_median": median,
        "confidence_lower_quantile": max(0.0, median - 0.1),
        "low_confidence_fraction": max(0.0, 1.0 - median),
        "previous_chunks": [] if previous is None else [previous],
        "error_32": error_32,
        "error_48": error_48,
        "error_64": error_64,
        "error_80": 2.0,
        "error_96": 2.0,
        "error_128": 2.0,
        "memory_gib": {
            "32": 17.5,
            "48": 23.5,
            "64": 29.5,
            "80": 35.5,
            "96": 41.5,
            "128": 44.4,
        },
    }


def _varied_payload() -> dict:
    rows = []
    for index, median in enumerate((0.1, 0.2, 0.85, 0.95)):
        long_chunk = median < 0.5
        rows.append(
            _row(
                median,
                1.2 if long_chunk else 0.2,
                0.7 if long_chunk else 0.35,
                0.25 if long_chunk else 0.8,
                sequence_id=f"train-{index}",
            )
        )
    rows.append(_row(0.15, 1.1, 0.65, 0.22, split="val", sequence_id="val-low"))
    rows.append(_row(0.9, 0.18, 0.3, 0.7, split="val", sequence_id="val-high"))
    return {"measured": True, "rows": rows}


class SchedulerTests(unittest.TestCase):
    def test_linear_model_follows_a_straight_error_rule(self) -> None:
        rows = []
        for median in np.linspace(0.05, 0.95, 12):
            rows.append(
                _row(
                    float(median),
                    1.5 - float(median),
                    0.7,
                    0.2 + float(median),
                    sequence_id=f"m{median:.2f}",
                )
            )
        rows.extend(
            [
                _row(0.1, 1.4, 0.6, 0.3, split="val", sequence_id="val-low"),
                _row(0.9, 0.6, 0.6, 1.1, split="val", sequence_id="val-high"),
            ]
        )
        saved = train_payload({"measured": False, "rows": rows}, penalty=0.0)["previous_accepted"]
        self.assertEqual(saved["evidence_gate"], "passed")
        self.assertLess(saved["train_mse"]["linear"], 1e-8)
        low = _row(0.1, 0.0, 0.0, 0.0)
        high = _row(0.9, 0.0, 0.0, 0.0)
        self.assertEqual(choose_length(saved, low, "linear"), 64)
        self.assertEqual(choose_length(saved, high, "linear"), 32)

    def test_mlp_beats_predicting_the_training_mean(self) -> None:
        saved = train_payload(_varied_payload(), penalty=0.0)["previous_accepted"]
        train_rows = [row for row in _varied_payload()["rows"] if row["split"] == "train"]
        targets = target_matrix(train_rows)
        mean_error = float(np.mean((targets - targets.mean(axis=0)) ** 2))
        self.assertLess(saved["train_mse"]["mlp"], mean_error * 0.5)
        self.assertIn(saved["selected_model"], {"linear", "mlp", "history_mlp", "history_tree"})
        self.assertTrue(saved["measured"])

    def test_history_model_uses_the_previous_chunk(self) -> None:
        rows = []
        for index in range(12):
            falling = index % 2 == 0
            previous = {
                "confidence_median": 0.1 if falling else 0.9,
                "confidence_lower_quantile": 0.05 if falling else 0.8,
                "low_confidence_fraction": 0.9 if falling else 0.05,
                "chosen_length": 48,
            }
            rows.append(
                _row(
                    0.5,
                    1.0 if falling else 0.2,
                    0.6,
                    0.2 if falling else 1.0,
                    previous=previous,
                    sequence_id=f"history-{index}",
                )
            )
        rows.append(
            _row(
                0.5,
                1.0,
                0.6,
                0.2,
                split="val",
                previous={
                    "confidence_median": 0.1,
                    "confidence_lower_quantile": 0.05,
                    "low_confidence_fraction": 0.9,
                    "chosen_length": 48,
                },
                sequence_id="val-falling",
            )
        )
        rows.append(
            _row(
                0.5,
                0.2,
                0.6,
                1.0,
                split="val",
                previous={
                    "confidence_median": 0.9,
                    "confidence_lower_quantile": 0.8,
                    "low_confidence_fraction": 0.05,
                    "chosen_length": 48,
                },
                sequence_id="val-steady",
            )
        )
        saved = train_payload({"measured": False, "rows": rows}, penalty=0.0, steps=1500)[
            "previous_accepted"
        ]
        self.assertLess(saved["train_mse"]["history_mlp"], saved["train_mse"]["linear"])
        self.assertLess(saved["train_mse"]["history_tree"], 1e-8)
        falling = rows[0]
        steady = rows[1]
        self.assertEqual(choose_length(saved, falling, "history_mlp"), 64)
        self.assertEqual(choose_length(saved, steady, "history_mlp"), 32)
        self.assertEqual(choose_length(saved, falling, "history_tree"), 64)
        self.assertEqual(choose_length(saved, steady, "history_tree"), 32)
        self.assertLessEqual(saved["models"]["history_tree"]["max_depth"], 3)
        current = feature_matrix([falling, steady], history=False)
        self.assertTrue(np.allclose(current[0], current[1]))

    def test_constant_labels_are_refused(self) -> None:
        rows = [_row(median, 1.0, 0.8, 0.2, sequence_id=f"same-{median}") for median in (0.2, 0.8)]
        with self.assertRaises(SchedulerError):
            train_payload({"measured": True, "rows": rows}, penalty=0.0)
        saved = train_payload(
            {"measured": True, "rows": rows},
            penalty=0.0,
            allow_constant_label=True,
        )["previous_accepted"]
        self.assertEqual(saved["evidence_gate"], "failed")
        self.assertFalse(saved["measured"])
        with self.assertRaises(SchedulerError):
            choose_length(saved, rows[0], "linear")

    def test_test_split_is_rejected(self) -> None:
        rows = [
            _row(0.2, 1.0, 0.5, 0.2),
            _row(0.9, 0.2, 0.4, 0.8, sequence_id="other"),
            _row(0.3, 1.0, 0.5, 0.2, split="test", sequence_id="held-out"),
        ]
        with self.assertRaises(SchedulerError):
            train_payload({"rows": rows}, penalty=0.0)

    def test_penalty_can_change_the_hindsight_length(self) -> None:
        errors = np.array([[0.20, 0.10, 0.096, 0.50, 0.50, 0.50]])
        memory = row_memory([{
            "memory_gib": {"32": 17.5, "48": 23.5, "64": 29.5, "80": 35.5, "96": 41.5, "128": 44.4},
        }])
        self.assertEqual(int(hindsight_lengths(errors, memory, 0.0)[0]), 64)
        self.assertEqual(int(hindsight_lengths(errors, memory, 0.01)[0]), 48)

    def test_three_feature_model_ignores_the_new_summaries(self) -> None:
        zeros = [0.0] * 6
        saved = {
            "scheduler_version": "0.3",
            "evidence_gate": "passed",
            "selected_model": "linear",
            "lambda_m_per_gib": 0.0,
            "lengths": [32, 48, 64, 80, 96, 128],
            "models": {"linear": {
                "kind": "linear",
                "history": False,
                "x_scale": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
                "coef": [[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], zeros, zeros, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
            }},
        }
        self.assertEqual(feature_names_for_model(saved["models"]["linear"]), LEGACY_FEATURES)
        row = _row(0.1, 0, 0, 0)
        row["median_speed_m"] = 1000.0
        row["confidence_drop"] = 1000.0
        row["overlap_disagreement_m"] = 1000.0
        self.assertEqual(choose_length(saved, row, "linear"), 32)

    def test_unknown_feature_width_is_rejected(self) -> None:
        zeros = [0.0] * 6
        saved = {
            "scheduler_version": "0.3",
            "evidence_gate": "passed",
            "selected_model": "linear",
            "lambda_m_per_gib": 0.0,
            "lengths": [32, 48, 64, 80, 96, 128],
            "models": {"linear": {
                "kind": "linear",
                "history": False,
                "x_scale": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
                "coef": [zeros, zeros, zeros, zeros, zeros],
            }},
        }
        with self.assertRaises(SchedulerError):
            choose_length(saved, _row(0.1, 0, 0, 0), "linear")

    def test_short_menu_ignores_a_longer_predicted_winner(self) -> None:
        predicted = np.array([1.0, 0.8, 0.7, 0.1, 0.1, 0.05])
        memory = np.array([17.5, 23.5, 29.5, 35.5, 41.5, 44.4])
        self.assertEqual(choose_from_prediction(predicted, memory, 0.0), 128)
        self.assertEqual(choose_from_prediction(predicted, memory, 0.0, [32, 48, 64]), 64)
        for menu in ((), [16], [32, 32], "32"):
            with self.assertRaises(SchedulerError):
                choose_from_prediction(predicted, memory, 0.0, menu)

    def test_short_menu_configs_point_at_the_saved_models(self) -> None:
        expected = {
            "linear.json": ("linear", "linear-lambda-0"),
            "mlp.json": ("mlp", "mlp-lambda-0"),
            "history_mlp.json": ("history_mlp", "history_mlp-lambda-0"),
            "history_tree.json": ("history_tree", "history_tree-lambda-0.05"),
        }
        for name, (model, folder) in expected.items():
            payload = json.loads((ROOT / "configs" / "short_menu" / name).read_text())
            self.assertEqual(payload["model_name"], model)
            self.assertEqual(payload["lengths"], [32, 48, 64])
            self.assertEqual(
                payload["scheduler_path"],
                f"results/vivian-11-25/test-policies/{folder}/scheduler.json",
            )
            self.assertTrue((ROOT / payload["scheduler_path"]).is_file())

    def test_saved_scheduler_reloads(self) -> None:
        saved = train_payload(_varied_payload(), penalty=0.0)["previous_accepted"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.json"
            path.write_text(json.dumps(saved))
            loaded = load_scheduler(path)
        self.assertEqual(choose_length(loaded, _row(0.1, 0, 0, 0), "linear"), 64)

    def test_command_trains_the_synthetic_fixture(self) -> None:
        fixture = ROOT / "fixtures" / "scheduler" / "synthetic_rows.json"
        with tempfile.TemporaryDirectory() as directory:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "train_scheduler.py"),
                    "--rows",
                    str(fixture),
                    "--out",
                    directory,
                    "--lambda",
                    "0",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            saved = load_scheduler(Path(directory) / "previous_accepted" / "scheduler.json")
        self.assertEqual(saved["device"], "cpu")
        self.assertEqual(saved["evidence_gate"], "passed")
        self.assertFalse(saved["measured"])
        self.assertEqual(set(saved["models"]), {"linear", "mlp", "history_mlp", "history_tree"})


class WeightedLogLinearTest(unittest.TestCase):
    def test_huge_scene_does_not_set_the_scale(self) -> None:
        features = np.array([[0.2, 0.1, 0.8], [0.8, 0.7, 0.1], [0.2, 0.1, 0.9]], dtype=float)
        targets = np.array(
            [
                [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
                [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0],
            ]
        )
        raw = LinearErrorModel().fit(features, targets).predict(features[:1])
        logged = fit_weighted_log_linear(features, targets)
        predicted = logged.predict(features[:1])
        self.assertTrue(np.all(predicted >= 0))
        self.assertLess(abs(predicted - targets[0]).mean(), abs(raw - targets[0]).mean())
        restored = LinearErrorModel.from_dict(logged.to_dict())
        np.testing.assert_allclose(restored.predict(features[:1]), predicted)


if __name__ == "__main__":
    unittest.main()
