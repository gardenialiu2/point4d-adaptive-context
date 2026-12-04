"""Explicit v0.2 action menus must not reinterpret existing v0.1 records."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_point4d.contracts import (
    LENGTHS, MANIFEST_VERSION, RESULT_VERSION, SIX_WAY_LENGTHS, THREE_WAY_LENGTHS, ChunkResult,
    ChunkWindow, CostRecord, GroundTruth, PolicyDecision, QuerySpec, SequenceManifest,
    TripleRecord, lengths_for_version, load_paired_record, load_triple_record,
    validate_chunk_result, validate_manifest, validate_triple_record,
)
from adaptive_point4d.data import build_manifest
from adaptive_point4d.metrics import score_chunk_result


def triple_fixture(last_frame=143):
    manifest = SequenceManifest("0.2", "unit", "unit-family", "train", "short_occlusion",
        "synthetic_fixture", list(range(last_frame + 1)), 1, 294, 518,
        [QuerySpec("p0", (10., 20.), "box"), QuerySpec("p1", (30., 40.), "box")],
        "ground_truth.json", "frame0_camera", 8, [32, 48, 64])
    truth = np.zeros((last_frame + 1, 2, 3)); truth[..., 2] = 2.
    gt = GroundTruth("0.1", "unit", "frame0_camera", list(range(last_frame + 1)), ["p0", "p1"],
                     truth, np.ones((last_frame + 1, 2), bool), np.ones((last_frame + 1, 2), bool))
    branches = {}
    for length, drift in ((32, .4), (48, .2), (64, 0.)):
        windows = [ChunkWindow(40, 40 + length - 1, length, "candidate", False)]
        while windows[-1].end < last_frame:
            start = windows[-1].end - 7; end = min(start + 47, last_frame)
            windows.append(ChunkWindow(start, end, end - start + 1, "continuation", end - start + 1 < 48))
        traj = truth[40:].copy(); traj[..., 0] += drift
        branches[length] = ChunkResult("0.2", "unit", f"constructed-end-{length}", f"diagnostic-{length}",
            length, 8, 40, 40 + length - 1, False, list(range(40, last_frame + 1)), ["p0", "p1"],
            traj, np.ones((last_frame - 39, 2)), windows,
            CostRecord(None, None, None, len(windows), False, "Constructed CPU test; no GPU costs"),
            "frame0_camera", "constructed-incoming")
    triple = TripleRecord("0.2", "constructed-triple", "unit", "constructed-incoming",
                           list(range(88, last_frame + 1)), ["p0", "p1"], last_frame, "fixed_48_overlap_8",
                           branches[32], branches[48], branches[64])
    return manifest, triple, gt


class ThreeWayContractsTest(unittest.TestCase):
    def test_legacy_defaults_and_fixtures_remain_legacy(self):
        self.assertEqual((LENGTHS, MANIFEST_VERSION, RESULT_VERSION), ((48, 64), "0.1", "0.1"))
        validate_manifest(build_manifest())
        pair = load_paired_record(ROOT / "fixtures/part_b/paired_record.json")
        self.assertEqual(pair.paired_version, "0.1")
        self.assertEqual(pair.branch_48.result_version, "0.1")

    def test_new_menu_requires_explicit_version_and_exact_lengths(self):
        manifest, _, _ = triple_fixture()
        SequenceManifest.from_dict(manifest.to_dict())
        self.assertEqual(lengths_for_version("0.2"), THREE_WAY_LENGTHS)
        self.assertEqual(lengths_for_version("0.3"), SIX_WAY_LENGTHS)
        with self.assertRaises(ValueError): validate_manifest(replace(manifest, manifest_version="0.1"))
        with self.assertRaises(ValueError): validate_manifest(replace(manifest, lengths=[48, 64]))
        with self.assertRaises(ValueError): lengths_for_version("0.4")

    def test_32_nonterminal_result_and_window_need_explicit_v02(self):
        _, triple, _ = triple_fixture()
        raw = triple.branch_32.to_dict()
        self.assertEqual(ChunkResult.from_dict(raw).length, 32)
        raw["result_version"] = "0.1"
        with self.assertRaises(ValueError): ChunkResult.from_dict(raw)
        with self.assertRaises(ValueError): ChunkWindow.from_dict(triple.branch_32.windows[0].to_dict())
        ChunkWindow.from_dict(triple.branch_32.windows[0].to_dict(), version="0.2")
        # A legacy truncated 32-frame ending is still legal; it is not a new action.
        ChunkWindow.from_dict({"start": 56, "end": 87, "length": 32, "role": "fixed", "terminal": True})

    def test_triple_rejects_different_incoming_states_query_order_or_endpoints(self):
        _, triple, _ = triple_fixture()
        validate_triple_record(triple)
        for altered in (replace(triple.branch_32, input_state_id="other"),
                        replace(triple.branch_32, query_ids=["p1", "p0"]),
                        replace(triple.branch_32, result_version="0.1")):
            with self.assertRaises(ValueError): validate_triple_record(replace(triple, branch_32=altered))
        with self.assertRaises(ValueError): validate_triple_record(replace(triple, endpoint_frame=142))
        with self.assertRaises(ValueError): validate_triple_record(replace(triple, continuation_policy="fixed_64"))

    def test_policy_action_32_and_shorten_do_not_sneak_into_legacy(self):
        base = {"policy_version": "0.2", "policy_name": "unit", "mode": "direct", "action": 32,
                "feature_version": "confidence-v1", "sequence_id": "unit", "state_id": "state",
                "availability": "previous_accepted", "seed": 0}
        PolicyDecision.from_dict(base)
        with self.assertRaises(ValueError): PolicyDecision.from_dict({**base, "policy_version": "0.1"})
        extend = {**base, "mode": "extend", "action": "shorten", "availability": "standard_pass"}
        PolicyDecision.from_dict(extend)
        with self.assertRaises(ValueError): PolicyDecision.from_dict({**extend, "policy_version": "0.1"})

    def test_terminal_continuation_cannot_exceed_fixed48(self):
        _, triple, _ = triple_fixture(last_frame=167)
        windows = [triple.branch_32.windows[0], ChunkWindow(64, 111, 48, "continuation", False),
                   ChunkWindow(104, 167, 64, "continuation", True)]
        altered = replace(triple.branch_32, windows=windows,
                          costs=replace(triple.branch_32.costs, n_passes=3))
        # This is otherwise internally consistent and ends at the common endpoint.
        validate_chunk_result(altered)
        with self.assertRaisesRegex(ValueError, "continuation passes cannot exceed"):
            validate_triple_record(replace(triple, branch_32=altered))

    def test_terminal_window_cannot_be_followed_by_another_continuation(self):
        _, triple, _ = triple_fixture()
        windows = list(triple.branch_32.windows)
        windows[1] = replace(windows[1], terminal=True)
        altered = replace(triple.branch_32, windows=windows)
        validate_chunk_result(altered)
        with self.assertRaisesRegex(ValueError, "terminal window may appear only at the end"):
            validate_triple_record(replace(triple, branch_32=altered))

    def test_one_exact_observation_cannot_win_with_111_missing_predictions(self):
        manifest, triple, gt = triple_fixture()
        spec = importlib.util.spec_from_file_location("score_triples_coverage", ROOT / "scripts/score_triples.py")
        scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
        partial = np.full_like(triple.branch_32.trajectories_global, np.nan)
        partial[88 - 40, 0] = gt.trajectories[88, 0]
        triple.branch_32 = replace(triple.branch_32, trajectories_global=partial)
        worse_complete = triple.branch_64.trajectories_global.copy()
        worse_complete[..., 0] = .4
        triple.branch_64 = replace(triple.branch_64, trajectories_global=worse_complete)
        result = scorer.score_triple(triple, gt, manifest, require_costs=False)
        self.assertEqual(result["error_32"], 0.)
        self.assertEqual(result["scores"]["32"], score_chunk_result(
            triple.branch_32, gt, triple.scoring_frame_ids, triple.query_ids).to_dict())
        coverage = result["branch_coverage"]["32"]
        self.assertEqual(coverage["n_valid_annotations"], 112)
        self.assertEqual(coverage["n_missing_predictions"], 111)
        self.assertAlmostEqual(coverage["valid_annotation_coverage"], 1 / 112)
        self.assertFalse(coverage["hindsight_eligible"])
        self.assertEqual(result["hindsight_best_lengths"], [48])
        self.assertEqual(result["hindsight_choice"], "48")

    def test_hindsight_is_unknown_when_every_branch_has_incomplete_predictions(self):
        manifest, triple, gt = triple_fixture()
        spec = importlib.util.spec_from_file_location("score_triples_none_eligible", ROOT / "scripts/score_triples.py")
        scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
        for length, branch in triple.branches.items():
            partial = np.full_like(branch.trajectories_global, np.nan)
            partial[88 - 40, 0] = gt.trajectories[88, 0]
            setattr(triple, f"branch_{length}", replace(branch, trajectories_global=partial))
        result = scorer.score_triple(triple, gt, manifest, require_costs=False)
        self.assertEqual([result[f"error_{length}"] for length in (32, 48, 64)], [0., 0., 0.])
        self.assertEqual(result["hindsight_eligible_lengths"], [])
        self.assertEqual(result["hindsight_best_lengths"], [])
        self.assertEqual(result["hindsight_choice"], "unknown")

    def test_relative_threeway_branch_paths_roundtrip_and_existing_metrics_score_them(self):
        manifest, triple, gt = triple_fixture()
        spec = importlib.util.spec_from_file_location("score_triples_cli", ROOT / "scripts/score_triples.py")
        scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory); raw = triple.to_dict()
            for length, branch in triple.branches.items():
                (folder / f"branch_{length}.json").write_text(json.dumps(branch.to_dict()))
                raw[f"branch_{length}"] = {"path": f"branch_{length}.json"}
            (folder / "triple.json").write_text(json.dumps(raw))
            loaded = load_triple_record(folder / "triple.json")
            with self.assertRaises(ValueError): scorer.score_triple(loaded, gt, manifest)
            result = scorer.score_triple(loaded, gt, manifest, require_costs=False)
            self.assertEqual(result["hindsight_best_lengths"], [64])
            self.assertTrue(result["hindsight_is_diagnostic"])
            self.assertFalse(result["measured_costs"])
            for length, branch in triple.branches.items():
                expected = score_chunk_result(branch, gt, triple.scoring_frame_ids, triple.query_ids)
                self.assertEqual(result[f"error_{length}"], expected.epe)
            (folder / "gt.json").write_text(json.dumps(gt.to_dict()))
            (folder / "manifest.json").write_text(json.dumps(manifest.to_dict()))
            args = ["--triple", str(folder / "triple.json"), "--ground-truth", str(folder / "gt.json"),
                    "--manifest", str(folder / "manifest.json"), "--out", str(folder / "scores.json"), "--allow-unmeasured"]
            scorer.main(args)
            before = (folder / "scores.json").read_bytes()
            with self.assertRaises(FileExistsError): scorer.main(args)
            self.assertEqual(before, (folder / "scores.json").read_bytes())


if __name__ == "__main__": unittest.main()
