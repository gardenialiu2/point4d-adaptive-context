"""Pair collection checks independent of CUDA or downloaded model/data files."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.contracts import (  # noqa: E402
    QuerySpec, SequenceManifest, load_paired_record,
)
from adaptive_point4d.paired_runner import (  # noqa: E402
    aggregate_pass_costs, collect_pair, save_raw_pass, snapshot_to_chunk_result,
    validate_execution_inputs, write_pair_outputs,
)


class FakeSession:
    """Deterministic stateful model whose long and short candidates differ."""

    def __init__(self, frames=144, mutate_incoming=False):
        self.frame_count = frames
        self.query_count = 2
        self.calls = []
        self.mutate_incoming = mutate_incoming

    def initial(self, length):
        return self._advance(None, length)

    def advance(self, snapshot, length):
        self.calls.append((snapshot.state_id, length))
        if self.mutate_incoming:
            snapshot.traj[0, 0, 0] += 1000
        return self._advance(snapshot, length)

    def _advance(self, previous, desired):
        start = 0 if previous is None else previous.end_frame - 7
        end = min(start + desired, self.frame_count) - 1
        length = end - start + 1
        traj = np.zeros((end + 1, 2, 3), dtype=np.float32)
        conf = np.zeros((end + 1, 2), dtype=np.float32)
        if previous is not None:
            traj[:previous.end_frame + 1] = previous.traj
            conf[:previous.end_frame + 1] = previous.conf
        local = np.repeat(np.arange(start, end + 1, dtype=np.float32)[:, None, None], 2, axis=1)
        local = np.repeat(local, 3, axis=2) + desired / 100.0
        confidence = np.full((length, 2), 0.5 + desired / 1000, dtype=np.float32)
        traj[start:] = local
        conf[start:] = confidence
        chunk = SimpleNamespace(
            start=start, end=end, length=length, terminal=length < desired,
            traj_global=local.copy(), pred_local=local.copy(), confidence=confidence.copy(),
            costs={"runtime_s": length / 10, "peak_cuda_allocated_bytes": desired * 2**20,
                   "peak_cuda_reserved_bytes": (desired + 1) * 2**20,
                   "encoded_frames": length, "n_passes": 1, "measured": False},
        )
        passes = (() if previous is None else previous.passes) + (chunk,)
        state_id = hashlib.sha256(traj.tobytes() + conf.tobytes()).hexdigest()
        return SimpleNamespace(state_id=state_id, end_frame=end, start_frame=start,
                               traj=traj, conf=conf, passes=passes)


def make_manifest(count=144, offset=1000):
    return SequenceManifest(
        manifest_version="0.1", sequence_id="actual-clip", scene_family_id="scene-a",
        split="train", condition="short_occlusion", example_origin="selected_existing",
        frame_ids=list(range(offset, offset + count)), sampling_stride=1,
        input_height=294, input_width=518,
        queries=[QuerySpec("id-b", (120., 80.), "person"),
                 QuerySpec("id-a", (200., 90.), "person")],
        annotation_path="never-opened-ground-truth.json", coordinate_frame="frame0_camera",
        overlap=8, lengths=[48, 64],
    )


class PairCollectionTest(unittest.TestCase):
    def test_branches_share_real_incoming_id_and_common_future_endpoint(self):
        session = FakeSession()
        manifest = make_manifest()
        collection = collect_pair(session, manifest, manifest.frame_ids)
        paired = collection.paired
        self.assertEqual(paired.incoming_state_id, collection.prefix.state_id)
        self.assertEqual(paired.branch_48.input_state_id, paired.branch_64.input_state_id)
        self.assertEqual(paired.branch_48.frame_ids, paired.branch_64.frame_ids)
        self.assertEqual(paired.branch_48.frame_ids[0], 1040)
        self.assertEqual(paired.endpoint_frame, 1143)
        self.assertEqual(paired.scoring_frame_ids, list(range(1088, 1144)))
        self.assertEqual([(w.start, w.end, w.role) for w in paired.branch_48.windows],
                         [(1040, 1087, "candidate"), (1080, 1127, "continuation"),
                          (1120, 1143, "continuation")])
        self.assertEqual([(w.start, w.end) for w in paired.branch_64.windows],
                         [(1040, 1103), (1096, 1143)])
        self.assertEqual(session.calls[0], (collection.prefix.state_id, 48))
        self.assertIn((collection.prefix.state_id, 64), session.calls)

    def test_shared_prefix_is_charged_once_and_continuation_costs_are_included(self):
        collection = collect_pair(FakeSession(), make_manifest(), make_manifest().frame_ids)
        self.assertEqual(collection.prefix_costs.n_passes, 1)
        self.assertAlmostEqual(collection.prefix_costs.runtime_s, 4.8)
        self.assertEqual(collection.paired.branch_48.costs.n_passes, 3)
        self.assertAlmostEqual(collection.paired.branch_48.costs.runtime_s, 12.)
        self.assertEqual(collection.paired.branch_64.costs.n_passes, 2)
        self.assertAlmostEqual(collection.paired.branch_64.costs.runtime_s, 11.2)
        self.assertEqual(collection.paired.branch_64.costs.peak_memory_mb, 64.)
        self.assertFalse(collection.paired.branch_48.costs.measured)

    def test_branch_order_does_not_change_outputs_or_shared_snapshot(self):
        manifest = make_manifest()
        first = collect_pair(FakeSession(), manifest, manifest.frame_ids, branch_order=(48, 64))
        second = collect_pair(FakeSession(), manifest, manifest.frame_ids, branch_order=(64, 48))
        np.testing.assert_array_equal(first.prefix.traj, second.prefix.traj)
        for length in (48, 64):
            a, b = first.final_snapshots[length], second.final_snapshots[length]
            self.assertEqual(a.state_id, b.state_id)
            np.testing.assert_array_equal(a.traj, b.traj)
            self.assertFalse(np.shares_memory(a.traj, first.prefix.traj))

    def test_mutating_backend_is_rejected(self):
        manifest = make_manifest()
        with self.assertRaisesRegex(RuntimeError, "mutated the shared incoming"):
            collect_pair(FakeSession(mutate_incoming=True), manifest, manifest.frame_ids)

    def test_source_ids_cannot_silently_be_replaced_with_model_indices(self):
        manifest = make_manifest()
        with self.assertRaisesRegex(ValueError, "frame IDs differ"):
            collect_pair(FakeSession(), manifest, list(range(144)))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            collect_pair(FakeSession(), manifest, np.arange(144) * 2)
        with self.assertRaisesRegex(ValueError, "full 48 and 64"):
            collect_pair(FakeSession(100), make_manifest(100), make_manifest(100).frame_ids)

    def test_inputs_must_match_query_order_pixels_and_original_frame_ids(self):
        manifest = make_manifest(2)
        images = np.zeros((2, 294, 518, 3), dtype=np.uint8)
        uv = np.asarray([q.pixel_xy for q in manifest.queries], dtype=np.float32)
        ids = [q.query_id for q in manifest.queries]
        validate_execution_inputs(images, uv, ids, manifest.frame_ids, manifest)
        with self.assertRaisesRegex(ValueError, "IDs/order"):
            validate_execution_inputs(images, uv[::-1], ids[::-1], manifest.frame_ids, manifest)
        with self.assertRaisesRegex(ValueError, "pixels/order"):
            validate_execution_inputs(images, uv + 1, ids, manifest.frame_ids, manifest)
        with self.assertRaisesRegex(ValueError, "frame IDs differ"):
            validate_execution_inputs(images, uv, ids, [0, 1], manifest)

    def test_outputs_roundtrip_with_raw_passes_and_no_annotations_loaded(self):
        manifest = make_manifest()
        collection = collect_pair(FakeSession(), manifest, manifest.frame_ids)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            ledger = write_pair_outputs(folder, collection, manifest.frame_ids)
            pair = load_paired_record(folder / "paired_record.json")
            self.assertEqual(pair.incoming_state_id, collection.prefix.state_id)
            self.assertEqual(pair.branch_48.query_ids, ["id-b", "id-a"])
            self.assertEqual(len(ledger["shared_prefix"]), 1)
            self.assertEqual(len(ledger["branch_48"]), 3)
            with np.load(folder / "branch_48/pass_002.npz", allow_pickle=False) as z:
                self.assertEqual(z["pred_local"].shape, (24, 2, 3))
                self.assertEqual(z["frame_ids"][[0, -1]].tolist(), [1120, 1143])
            with self.assertRaises(FileExistsError):
                write_pair_outputs(folder, collection, manifest.frame_ids)

    def test_unmeasured_or_missing_costs_do_not_become_measured(self):
        chunk = SimpleNamespace(costs={"runtime_s": 1., "n_passes": 1})
        costs = aggregate_pass_costs([chunk])
        self.assertFalse(costs.measured)
        self.assertIsNone(costs.peak_memory_mb)
        with self.assertRaises(ValueError):
            costs.require_measured()

    def test_failed_long_branch_keeps_prior_passes_and_failure_event(self):
        class FailingLongSession(FakeSession):
            def advance(self, snapshot, length):
                if length == 64:
                    raise RuntimeError("simulated memory failure")
                return super().advance(snapshot, length)

        events = []
        manifest = make_manifest()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            def journal(stage, index, chunk, snapshot):
                save_raw_pass(folder, stage, index, chunk, manifest.frame_ids)
            with self.assertRaisesRegex(RuntimeError, "memory failure"):
                collect_pair(FailingLongSession(), manifest, manifest.frame_ids,
                             on_event=events.append, on_pass=journal)
            self.assertTrue((folder / "shared_prefix/pass_000.npz").is_file())
            self.assertTrue((folder / "branch_48/pass_002.npz").is_file())
            self.assertFalse((folder / "paired_record.json").exists())
            completed = [event for event in events if event["event"] == "pass_completed"]
            self.assertEqual(len(completed), 4)
            self.assertEqual(events[-1]["event"], "pass_failed")
            self.assertEqual(events[-1]["stage"], "branch_64")
            self.assertGreaterEqual(events[-1]["wall_seconds"], 0)

    def test_real_session_protocol_with_deterministic_cpu_backend(self):
        from adaptive_point4d.handoff import Appearance, TrackerSession

        class Backend:
            measured = False
            overlap_strategy = "smooth"
            def synchronize(self): pass
            def reset_peak_memory(self): pass
            def memory(self):
                return {"peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None}
            def encode(self, frames): return frames
            def lift(self, cache, uv):
                return np.column_stack([uv, np.full(len(uv), 2.)])
            def geometry(self, cache, local_frames):
                return np.ones((len(list(local_frames)) * 3, 3), dtype=np.float32)
            def align(self, old, new): return 1., np.eye(3), np.zeros(3)
            def project(self, xyz, cache): return xyz[:, :2]
            def decode(self, cache, xyz, uv, n_local, appearance):
                trajectory = xyz[None] + np.arange(n_local)[:, None, None] * 0.01
                descriptor = appearance or Appearance(np.zeros((1, len(xyz), 3), dtype=np.float32))
                return trajectory, np.ones((n_local, len(xyz))), descriptor
            def release(self, cache): pass

        manifest = replace(make_manifest(), input_height=4, input_width=6,
                           queries=[QuerySpec("id-b", (1., 1.), "person"),
                                    QuerySpec("id-a", (3., 2.), "person")])
        images = np.zeros((144, 4, 6, 3), dtype=np.uint8)
        uv = np.asarray([query.pixel_xy for query in manifest.queries], dtype=np.float32)
        session = TrackerSession(None, images, uv, backend=Backend())
        collection = collect_pair(session, manifest, manifest.frame_ids)
        self.assertEqual(collection.paired.branch_48.costs.n_passes, 3)
        self.assertEqual(collection.paired.branch_64.costs.n_passes, 2)
        self.assertFalse(collection.paired.branch_48.costs.measured)
        np.testing.assert_allclose(collection.paired.branch_48.trajectories_global,
                                   collection.paired.branch_64.trajectories_global, atol=1e-5)

    def test_cli_preserves_failed_record_and_refuses_existing_output(self):
        module_spec = importlib.util.spec_from_file_location("collect_pairs_cli", ROOT / "scripts/collect_pairs.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = ["--manifest", str(folder / "missing.json"), "--sequence-manifest",
                    str(folder / "missing-sequence.json"), "--output", str(folder / "out"), "--dry-run"]
            with self.assertRaises(FileNotFoundError):
                module.main(args)
            record = json.loads((folder / "out/run.json").read_text())
            self.assertEqual(record["status"], "failed")
            with self.assertRaises(FileExistsError):
                module.main(args)
            self.assertEqual(record, json.loads((folder / "out/run.json").read_text()))


if __name__ == "__main__":
    unittest.main()
