"""December 1 diagnostics: six-length fixed, random, and forced-switch runs,
tree decision logging, clip difficulty, and the leave-one-video-out ablation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_point4d.runner import policy_contract, run_policy_session  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("learned_direct_tests", ROOT / "tests" / "test_learned_direct.py")
_LEARNED = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = _LEARNED
_SPEC.loader.exec_module(_LEARNED)
AnalyticSession = _LEARNED.AnalyticSession
manifest = _LEARNED._manifest
flat_scheduler = _LEARNED._flat_scheduler

import clip_difficulty  # noqa: E402

FRAMES = 1000


def run(policy: str, config: dict | None, directory: str, frames: int = FRAMES):
    path = None
    if config is not None:
        path = Path(directory) / f"{policy}.json"
        path.write_text(json.dumps(config))
    return run_policy_session(AnalyticSession(frames), manifest(frames), np.arange(100, 100 + frames),
                              policy, config_path=path)


def actions(outcome) -> list[int]:
    return [int(record["decision"]["action"]) for record in outcome.decisions]


class DiagnosticPolicyTests(unittest.TestCase):
    def test_fixed_runs_one_length_from_the_first_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for length in (32, 80, 96, 128):
                outcome = run("diag_fixed", {"length": length}, directory)
                self.assertEqual(set(actions(outcome)), {length})
                self.assertTrue(all(record["decision"]["policy_version"] == "0.3" for record in outcome.decisions))
                self.assertEqual(outcome.snapshot.end_frame, FRAMES - 1)

    def test_fixed_48_diagnostic_matches_the_original_fixed_48_windows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            diagnostic = run("diag_fixed", {"length": 48}, directory)
            original = run("fixed_48", None, directory)
        windows = lambda outcome: [(p["window"]["model_start"], p["window"]["model_end"]) for p in outcome.passes]
        self.assertEqual(windows(diagnostic), windows(original))
        self.assertEqual(len(original.passes), 25)

    def test_random_starts_at_48_repeats_by_seed_and_varies_across_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = actions(run("diag_random", {"seed": 0}, directory))
            again = actions(run("diag_random", {"seed": 0}, directory))
            other = actions(run("diag_random", {"seed": 1}, directory))
        self.assertEqual(first[0], 48)
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        self.assertTrue(set(first) <= {32, 48, 64, 80, 96, 128})
        self.assertGreater(len(set(first)), 2)

    def test_forced_switch_changes_exactly_one_decision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for length in (32, 96):
                for decision in (5, 10, 15, 20):
                    chosen = actions(run("diag_forced_switch",
                                         {"switch_length": length, "switch_decision": decision}, directory))
                    self.assertEqual(chosen[decision], length)
                    self.assertTrue(all(value == 48 for index, value in enumerate(chosen) if index != decision))

    def test_bad_settings_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "at least 1"):
                run("diag_forced_switch", {"switch_length": 96, "switch_decision": 0}, directory)
            with self.assertRaisesRegex(ValueError, "must be one of"):
                run("diag_fixed", {"length": 50}, directory)
            with self.assertRaises(KeyError):
                run("diag_random", {}, directory)

    def test_old_manifest_cannot_run_a_diagnostic(self) -> None:
        old = manifest()
        old.manifest_version = "0.2"
        old.lengths = [32, 48, 64]
        with self.assertRaisesRegex(ValueError, "manifest_version=0.3"):
            policy_contract("diag_fixed", old)


class TreeDecisionLogTests(unittest.TestCase):
    def test_learned_direct_logs_the_features_it_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            scheduler = Path(directory) / "scheduler.json"
            scheduler.write_text(json.dumps(flat_scheduler(96)))
            config = {"scheduler_path": str(scheduler), "model_name": "linear"}
            outcome = run("learned_direct", config, directory, frames=300)
        first, second = outcome.decisions[0], outcome.decisions[1]
        self.assertIsNone(first["scheduler_inputs"])
        current = second["scheduler_inputs"]["current"]
        for name in ("confidence_median", "confidence_lower_quantile", "median_speed_m",
                     "confidence_drop", "overlap_disagreement_m", "chosen_length"):
            self.assertIn(name, current)
        self.assertNotIn("traj_tail", current)
        self.assertEqual(current["chosen_length"], 48)
        third = outcome.decisions[2]["scheduler_inputs"]
        self.assertEqual(len(third["history"]), 1)
        self.assertEqual(third["current"]["chosen_length"], 96)
        json.dumps([record["scheduler_inputs"] for record in outcome.decisions])

    def test_non_learned_policies_log_no_scheduler_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outcome = run("fixed_48", None, directory, frames=200)
        self.assertTrue(all(record["scheduler_inputs"] is None for record in outcome.decisions))


class DryRunTests(unittest.TestCase):
    def test_every_group_plans_the_declared_runs(self) -> None:
        expected = {"check": 1, "G1": 13, "G2": 39, "G3": 26, "G4": 39, "G5": 40}
        with tempfile.TemporaryDirectory() as directory:
            for group, runs in expected.items():
                completed = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/run_diagnostics.py"), group, "--dry-run",
                     "--output", directory],
                    capture_output=True, text=True, check=True,
                )
                plan = json.loads(completed.stdout.splitlines()[0])
                self.assertEqual(plan["runs"], runs, group)
            switch = json.loads((Path(directory) / "G5/configs/switch_96_at_15.json").read_text())
            self.assertEqual(switch, {"base_length": 48, "switch_length": 96, "switch_decision": 15})


class ClipDifficultyTests(unittest.TestCase):
    def test_runs_break_on_invalid_frames(self) -> None:
        hidden = np.array([1, 1, 0, 1, 1, 1, 1, 0], dtype=bool)
        valid = np.array([1, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
        self.assertEqual(clip_difficulty.runs(hidden, valid), [2, 2, 1])

    def test_stats_on_a_constructed_clip(self) -> None:
        frames, queries = 100, 2
        traj = np.zeros((frames, queries, 3))
        traj[:, 0, 0] = np.arange(frames) * 0.01
        traj[:, 1, 0] = np.arange(frames) * 0.03
        visible = np.ones((frames, queries), dtype=bool)
        visible[10:60, 0] = False
        stats = clip_difficulty.clip_stats({
            "trajectories": traj.tolist(), "visibility": visible.tolist(),
            "valid": np.ones((frames, queries), dtype=bool).tolist(), "coordinate_frame": "world",
        })
        self.assertAlmostEqual(stats["hidden_fraction"], 50 / 200)
        self.assertEqual(stats["hidden_runs"], 1)
        self.assertEqual(stats["runs_within_40"], 0.0)
        self.assertAlmostEqual(stats["speed_median_m_per_frame"], 0.02)


def synthetic_rows() -> dict:
    generator = np.random.default_rng(0)
    rows = []
    for video in range(4):
        for boundary in range(6):
            chunk = {
                "confidence_median": float(generator.uniform(2, 50)),
                "confidence_lower_quantile": float(generator.uniform(1, 20)),
                "median_speed_m": float(generator.uniform(0.001, 0.05)),
                "confidence_drop": float(generator.uniform(-5, 5)),
                "overlap_disagreement_m": float(generator.uniform(0.0, 0.1)),
            }
            previous = [dict(chunk, chosen_length=48) for _ in range(min(boundary, 2))]
            row = dict(chunk, sequence_id=f"video{video}", split="train", boundary_index=boundary,
                       previous_chunks=previous)
            for length in (32, 48, 64, 80, 96, 128):
                row[f"error_{length}"] = float(1.0 + generator.normal(0, 0.05))
            rows.append(row)
    return {"rows": rows}


class AblationScriptTests(unittest.TestCase):
    def test_lovo_ablation_runs_and_reports_every_variant(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rows = Path(directory) / "rows.json"
            rows.write_text(json.dumps(synthetic_rows()))
            out = Path(directory) / "out.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/ablate_scheduler_lovo.py"),
                            "--rows", str(rows), "--out", str(out)],
                           capture_output=True, text=True, check=True)
            report = json.loads(out.read_text())
        results = report["results"]
        for name in ("always_48", "best_fixed_on_rest", "hindsight", "deployed", "mean_leaf", "confidence_only",
                     "motion_only", "no_history", "min_leaf_16", "min_leaf_32", "short_menu", "gate_5cm", "linear"):
            self.assertIn(name, results)
            self.assertEqual(results[name]["rows"], 24)
        self.assertEqual(results["always_48"]["saved_vs_48_m"], 0.0)
        self.assertGreaterEqual(results["hindsight"]["saved_vs_48_m"], results["deployed"]["saved_vs_48_m"])
        self.assertTrue(set(results["short_menu"]["length_counts"]) >= {"32", "48", "64"})
        self.assertEqual(sum(results["short_menu"]["length_counts"][key] for key in ("80", "96", "128")), 0)


if __name__ == "__main__":
    unittest.main()
