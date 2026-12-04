"""learned_direct reads a saved scheduler and does not open ground truth."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    SIX_WAY_LENGTHS,
    ChunkResult,
    ChunkWindow,
    CostRecord,
    QuerySpec,
    SequenceManifest,
)
from adaptive_point4d.policies import decide  # noqa: E402
from adaptive_point4d.runner import policy_contract, run_policy_session  # noqa: E402
from adaptive_point4d.scheduler import LENGTHS, train_payload  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "three_way_policy_tests", ROOT / "tests" / "test_three_way_policy.py"
)
_THREE_WAY = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = _THREE_WAY
_SPEC.loader.exec_module(_THREE_WAY)
AnalyticSession = _THREE_WAY.AnalyticSession


def _constant_chunk(value: float) -> ChunkResult:
    confidence = np.full((4, 2), value, dtype=float)
    return ChunkResult(
        result_version="0.3",
        sequence_id="unit",
        state_id="finished",
        config_id="unit",
        length=4,
        overlap=8,
        candidate_start=0,
        candidate_end=3,
        terminal=True,
        frame_ids=[0, 1, 2, 3],
        query_ids=["p0", "p1"],
        trajectories_global=np.zeros((4, 2, 3)),
        confidence=confidence,
        windows=[ChunkWindow(0, 3, 4, "candidate", True)],
        costs=CostRecord(None, None, None, 1, False, "constructed"),
        coordinate_frame="frame0_camera",
        input_state_id="incoming",
    )


def _row(value: float, best: int) -> dict:
    low = 1.0 if value < 0.5 else 0.0
    row = {
        "split": "train",
        "availability": "previous_accepted",
        "sequence_id": f"clip-{best}",
        "confidence_median": value,
        "confidence_lower_quantile": value,
        "low_confidence_fraction": low,
        "previous_chunks": [],
    }
    for length in LENGTHS:
        row[f"error_{length}"] = 0.1 if length == best else 1.0
    return row


def _manifest(count: int = 200) -> SequenceManifest:
    return SequenceManifest(
        "0.3",
        "learned-unit",
        "learned-family",
        "val",
        "short_occlusion",
        "synthetic_fixture",
        list(range(100, 100 + count)),
        1,
        4,
        6,
        [QuerySpec("p0", (1.0, 1.0), "object"), QuerySpec("p1", (3.0, 2.0), "object")],
        "/must/not/read/annotations.json",
        "frame0_camera",
        8,
        list(SIX_WAY_LENGTHS),
    )


def _flat_scheduler(winner: int) -> dict:
    """A linear model whose prediction ignores the confidence values."""

    intercept = [0.1 if length == winner else 1.0 for length in LENGTHS]
    zeros = [0.0] * len(LENGTHS)
    width = 6
    return {
        "scheduler_version": "0.3",
        "evidence_gate": "passed",
        "selected_model": "linear",
        "lambda_m_per_gib": 0.0,
        "lengths": list(LENGTHS),
        "models": {
            "linear": {
                "kind": "linear",
                "history": False,
                "x_scale": {"mean": [0.0] * width, "std": [1.0] * width},
                "coef": [zeros] * width + [intercept],
            }
        },
    }


class LearnedDirectTests(unittest.TestCase):
    def test_each_length_can_be_chosen(self) -> None:
        values = (0.10, 0.20, 0.30, 0.40, 0.60, 0.80)
        rows = [_row(value, length) for value, length in zip(values, LENGTHS)]
        saved = train_payload({"measured": False, "rows": rows}, penalty=0.0, tree_depth=3)[
            "previous_accepted"
        ]
        self.assertEqual(saved["lengths"], list(LENGTHS))
        self.assertEqual(saved["evidence_gate"], "passed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.json"
            path.write_text(json.dumps(saved))
            config = Path(directory) / "policy.json"
            config.write_text(json.dumps({
                "scheduler_path": str(path),
                "model_name": "history_tree",
                "annotation_path": str(Path(directory) / "ground_truth.json"),
            }))
            opened: list[str] = []
            real_read = Path.read_text

            def tracking_read(self: Path, *args, **kwargs):
                opened.append(str(self))
                if "ground_truth" in str(self) or "annotation" in str(self):
                    raise AssertionError(f"opened {self}")
                return real_read(self, *args, **kwargs)

            with mock.patch.object(Path, "read_text", tracking_read):
                chosen = [
                    decide(
                        "learned_direct",
                        sequence_id="unit",
                        state_id="finished",
                        availability="previous_accepted",
                        result=_constant_chunk(value),
                        config_path=config,
                    ).action
                    for value in values
                ]
        self.assertEqual(chosen, list(LENGTHS))
        self.assertTrue(opened)
        self.assertTrue(all(Path(name).name in {"scheduler.json", "policy.json"} for name in opened))

    def test_short_menu_refuses_the_long_lengths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.json"
            path.write_text(json.dumps(_flat_scheduler(128)))
            config = Path(directory) / "policy.json"
            config.write_text(json.dumps({
                "scheduler_path": str(path),
                "model_name": "linear",
                "lengths": [32, 48, 64],
            }))
            action = decide(
                "learned_direct",
                sequence_id="unit",
                state_id="finished",
                availability="previous_accepted",
                result=_constant_chunk(0.2),
                config_path=config,
            ).action
        self.assertEqual(action, 32)

    def test_missing_scheduler_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "policy.json"
            config.write_text(json.dumps({"model_name": "linear"}))
            with self.assertRaisesRegex(ValueError, "scheduler_path"):
                decide(
                    "learned_direct",
                    sequence_id="unit",
                    state_id="finished",
                    availability="previous_accepted",
                    result=_constant_chunk(0.2),
                    config_path=config,
                )

    def test_runner_uses_the_saved_length_and_leaves_annotations_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.json"
            path.write_text(json.dumps(_flat_scheduler(96)))
            config = Path(directory) / "policy.json"
            config.write_text(json.dumps({"scheduler_path": str(path), "model_name": "linear"}))
            opened: list[str] = []
            real_read = Path.read_text

            def tracking_read(self: Path, *args, **kwargs):
                opened.append(str(self))
                if "annotation" in str(self) or "ground_truth" in str(self):
                    raise AssertionError(f"opened {self}")
                return real_read(self, *args, **kwargs)

            with mock.patch.object(Path, "read_text", tracking_read):
                run = run_policy_session(
                    AnalyticSession(200),
                    _manifest(200),
                    np.arange(100, 300),
                    "learned_direct",
                    config_path=config,
                )
        actions = [record["decision"]["action"] for record in run.decisions]
        self.assertEqual(actions[0], 48)
        self.assertIn(96, actions)
        self.assertTrue(all(record["decision"]["policy_version"] == "0.3" for record in run.decisions))
        self.assertEqual(run.result.result_version, "0.3")
        self.assertTrue(all("annotation" not in name and "ground_truth" not in name for name in opened))

    def test_old_manifest_cannot_run_learned_direct(self) -> None:
        manifest = _manifest()
        manifest.manifest_version = "0.2"
        manifest.lengths = [32, 48, 64]
        with self.assertRaisesRegex(ValueError, "manifest_version=0.3"):
            policy_contract("learned_direct", manifest)


if __name__ == "__main__":
    unittest.main()
