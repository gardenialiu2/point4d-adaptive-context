"""Three-way collector checks using explicit synthetic CPU tracker doubles."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_point4d.contracts import QuerySpec, SequenceManifest, load_triple_record
from adaptive_point4d.triple_runner import collect_triple, save_triple_pass, write_triple_outputs

FAKE_SPEC = importlib.util.spec_from_file_location("paired_test_double", ROOT / "tests/test_paired_runner.py")
FAKES = importlib.util.module_from_spec(FAKE_SPEC)
FAKE_SPEC.loader.exec_module(FAKES)


def manifest(count=144, offset=1000):
    return replace(FAKES.make_manifest(count, offset), manifest_version="0.2", lengths=[32, 48, 64])


class TripleRunnerTest(unittest.TestCase):
    def test_same_actual_snapshot_three_independent_candidates_and_common_endpoint(self):
        session = FAKES.FakeSession(); spec = manifest()
        collection = collect_triple(session, spec, spec.frame_ids)
        triple = collection.triple
        self.assertEqual(triple.incoming_state_id, collection.prefix.state_id)
        self.assertEqual(triple.scoring_frame_ids, list(range(1072, 1144)))
        self.assertEqual(triple.endpoint_frame, 1143)
        for length, branch in triple.branches.items():
            self.assertEqual(branch.result_version, "0.2")
            self.assertEqual(branch.length, length)
            self.assertEqual(branch.input_state_id, collection.prefix.state_id)
            self.assertEqual(branch.candidate_start, 1040)
            self.assertEqual(branch.frame_ids[-1], 1143)
            self.assertIn((collection.prefix.state_id, length), session.calls)
            self.assertTrue(all(window.length == 48 or window.terminal for window in branch.windows[1:]))
        self.assertEqual([(w.start, w.end) for w in triple.branch_32.windows],
                         [(1040, 1071), (1064, 1111), (1104, 1143)])

    def test_branch_order_isolation_and_every_actual_pass_cost_is_retained(self):
        spec = manifest()
        first = collect_triple(FAKES.FakeSession(), spec, spec.frame_ids)
        reverse = collect_triple(FAKES.FakeSession(), spec, spec.frame_ids, branch_order=(64, 48, 32))
        self.assertEqual(first.prefix_costs.n_passes, 1)
        self.assertAlmostEqual(first.prefix_costs.runtime_s, 4.8)
        for length, branch in first.triple.branches.items():
            np.testing.assert_array_equal(branch.trajectories_global,
                                           reverse.triple.branches[length].trajectories_global)
            self.assertEqual(branch.state_id, reverse.triple.branches[length].state_id)
            self.assertFalse(branch.costs.measured)
        self.assertEqual(first.triple.branch_32.costs.n_passes, 3)
        self.assertAlmostEqual(first.triple.branch_32.costs.runtime_s, 12.)
        self.assertEqual(first.triple.branch_48.costs.n_passes, 3)
        self.assertEqual(first.triple.branch_64.costs.n_passes, 2)

    def test_legacy_manifest_and_incomplete_candidate_are_rejected_before_inference(self):
        with self.assertRaisesRegex(ValueError, "manifest_version 0.2"):
            collect_triple(FAKES.FakeSession(), FAKES.make_manifest(), manifest().frame_ids)
        with self.assertRaisesRegex(ValueError, "full 32,48,64"):
            spec = manifest(100)
            collect_triple(FAKES.FakeSession(100), spec, spec.frame_ids)
        with self.assertRaisesRegex(RuntimeError, "mutated"):
            spec = manifest()
            collect_triple(FAKES.FakeSession(mutate_incoming=True), spec, spec.frame_ids)

    def test_failed_third_branch_preserves_prefix_32_48_raw_passes_and_failure_cost(self):
        class FailingLong(FAKES.FakeSession):
            def advance(self, snapshot, length):
                if length == 64: raise RuntimeError("simulated 64 OOM")
                return super().advance(snapshot, length)
        spec = manifest(); events = []
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            def journal(stage, index, chunk, snapshot):
                save_triple_pass(folder, stage, index, chunk, spec.frame_ids)
            with self.assertRaisesRegex(RuntimeError, "simulated 64 OOM"):
                collect_triple(FailingLong(), spec, spec.frame_ids, on_pass=journal, on_event=events.append)
            self.assertTrue((folder / "shared_prefix/pass_000.npz").exists())
            self.assertTrue((folder / "branch_32/pass_002.npz").exists())
            self.assertTrue((folder / "branch_48/pass_002.npz").exists())
            self.assertEqual(events[-1]["event"], "pass_failed")
            self.assertGreaterEqual(events[-1]["wall_seconds"], 0.)
            self.assertFalse((folder / "triple_record.json").exists())

    def test_new_outputs_roundtrip_raw_passes_and_refuse_overwriting(self):
        spec = manifest(); collection = collect_triple(FAKES.FakeSession(), spec, spec.frame_ids)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            write_triple_outputs(folder, collection, spec.frame_ids)
            restored = load_triple_record(folder / "triple_record.json")
            self.assertEqual(restored.triple_id, collection.triple.triple_id)
            self.assertEqual(restored.branch_32.query_ids, ["id-b", "id-a"])
            with np.load(folder / "branch_32/pass_000.npz", allow_pickle=False) as raw:
                self.assertEqual(raw["confidence"].shape, (32, 2))
                self.assertEqual(raw["frame_ids"][[0, -1]].tolist(), [1040, 1071])
            with self.assertRaises(FileExistsError): write_triple_outputs(folder, collection, spec.frame_ids)

    def test_collector_cli_dry_run_uses_real_inputs_without_loading_model_or_labels(self):
        module_spec = importlib.util.spec_from_file_location("collect_triples_cli", ROOT / "scripts/collect_triples.py")
        cli = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory); images = folder / "images"; images.mkdir()
            for index in range(112):
                cv2.imwrite(str(images / f"{index:04d}.png"), np.zeros((4, 6, 3), np.uint8))
            runner = {"schema_version": 1, "sequence_id": "actual-clip", "input": "images",
                      "max_frames": 112, "frame_step": 1, "start_frame": 0, "image_hw": [4, 6],
                      "queries": {"type": "explicit", "uv": [[1., 1.], [3., 2.]], "ids": ["id-b", "id-a"]}}
            spec = replace(manifest(112, 0), input_height=4, input_width=6,
                           queries=[QuerySpec("id-b", (1., 1.), "person"), QuerySpec("id-a", (3., 2.), "person")])
            (folder / "runner.json").write_text(json.dumps(runner))
            (folder / "sequence.json").write_text(json.dumps(spec.to_dict()))
            args = ["--manifest", str(folder / "runner.json"), "--sequence-manifest", str(folder / "sequence.json"),
                    "--output", str(folder / "output"), "--dry-run"]
            cli.main(args)
            record = json.loads((folder / "output/run.json").read_text())
            self.assertEqual(record["status"], "inputs_validated_no_inference")
            self.assertEqual(record["candidate_lengths"], [32, 48, 64])
            self.assertEqual(record["scoring_frame_ids"], list(range(72, 112)))
            before = (folder / "output/run.json").read_bytes()
            with self.assertRaises(FileExistsError): cli.main(args)
            self.assertEqual(before, (folder / "output/run.json").read_bytes())
            spec.manifest_version = "0.1"; spec.lengths = [48, 64]
            (folder / "sequence.json").write_text(json.dumps(spec.to_dict()))
            args[args.index(str(folder / "output"))] = str(folder / "failed")
            with self.assertRaisesRegex(ValueError, "explicit version 0.2"):
                cli.main(args)
            self.assertEqual(json.loads((folder / "failed/run.json").read_text())["status"], "failed")


if __name__ == "__main__": unittest.main()
