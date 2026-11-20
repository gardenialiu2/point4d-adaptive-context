"""Decision features must not read future continuations or annotation files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("export_pair_features", ROOT / "scripts/export_pair_features.py")
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)

from adaptive_point4d.contracts import ChunkResult, FeatureRecord  # noqa: E402


def write_json(path, value):
    path.write_text(json.dumps(value))


def fixture(folder):
    folder.mkdir()
    frames = list(range(1000, 1200))
    manifest = {"manifest_version": "0.1", "sequence_id": "clip", "scene_family_id": "scene",
        "split": "train", "condition": "short_occlusion", "example_origin": "synthetic_fixture",
        "frame_ids": frames, "sampling_stride": 1, "input_height": 294, "input_width": 518,
        "queries": [{"query_id": "b", "pixel_xy": [20., 30.], "object_id": "person"},
                    {"query_id": "a", "pixel_xy": [40., 50.], "object_id": "person"}],
        "annotation_path": "must-not-read-labels.json", "coordinate_frame": "frame0_camera",
        "overlap": 8, "lengths": [48, 64]}
    write_json(folder / "run.json", {"status": "completed", "dry_run": False,
        "incoming_state_id": "actual-prefix-state", "source_frame_ids": frames, "sequence_manifest": manifest})
    write_json(folder / "paired_record.json", {"pair_id": "pair-real-identities", "sequence_id": "clip",
        "query_ids": ["b", "a"], "incoming_state_id": "actual-prefix-state",
        "branch_48": {"path": "NEVER-READ-WHOLE-BRANCH.json"},
        "branch_64": {"path": "NEVER-READ-LONG-BRANCH.json"}})
    ledger = {"shared_prefix": [], "branch_48": [], "branch_64": []}
    events = []
    def add(stage, start, end, confidence, incoming, outgoing):
        index = len(ledger[stage]); length = end - start + 1
        (folder / stage).mkdir(exist_ok=True)
        name = f"{stage}/pass_{index:03d}.npz"
        values = np.broadcast_to(np.asarray(confidence, dtype=np.float32), (length, 2)).copy()
        np.savez_compressed(folder / name, confidence=values,
                            traj_global=np.ones((length, 2, 3), dtype=np.float32),
                            pred_local=np.ones((length, 2, 3), dtype=np.float32),
                            frame_ids=np.arange(1000 + start, 1000 + end + 1),
                            model_frame_ids=np.arange(start, end + 1))
        cost = {"runtime_s": 1., "n_passes": 1, "measured": False,
                "peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None}
        ledger[stage].append({"raw_output": name, "start": 1000 + start, "end": 1000 + end,
                             "model_start": start, "model_end": end, "length": length,
                             "terminal": False, "costs": cost})
        events.append({"event": "pass_completed", "stage": stage, "pass_index": index,
                       "input_state_id": incoming, "output_state_id": outgoing,
                       "start": 1000 + start, "end": 1000 + end, "costs": cost})
    add("shared_prefix", 0, 47, [1000., 2000.], "initial", "prior-prefix-state")
    add("shared_prefix", 40, 87, [.1, .3], "prior-prefix-state", "actual-prefix-state")
    add("branch_48", 80, 127, [.2, .8], "actual-prefix-state", "actual-standard-state")
    add("branch_48", 120, 167, [999., 999.], "actual-standard-state", "future-state")
    add("branch_64", 80, 143, [777., 777.], "actual-prefix-state", "unavailable-long-state")
    write_json(folder / "pass_ledger.json", ledger)
    (folder / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return folder


def mutate_confidence(path, value):
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    arrays["confidence"] = np.full_like(arrays["confidence"], value)
    np.savez_compressed(path, **arrays)


def features(output, stage):
    return json.loads((output / stage / "features.json").read_text())


class PairFeatureExportTest(unittest.TestCase):
    def test_scopes_state_ids_queries_windows_and_untuned_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = fixture(root / "pair")
            result = exporter.export_features(source, root / "features")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["incoming_state_id"], "actual-prefix-state")
            previous = FeatureRecord.from_dict(features(root / "features", "previous_accepted"))
            standard = FeatureRecord.from_dict(features(root / "features", "standard_pass"))
            self.assertEqual(previous.state_id, "actual-prefix-state")
            self.assertEqual(standard.state_id, "actual-standard-state")
            self.assertEqual(previous.query_ids, ["b", "a"])
            self.assertAlmostEqual(previous.confidence_median, .2, places=6)
            self.assertAlmostEqual(standard.confidence_median, .5, places=6)
            for stage, expected in (("previous_accepted", [1040, 1087]), ("standard_pass", [1080, 1127])):
                raw = json.loads((root / "features" / stage / "chunk_result.json").read_text())
                scoped = ChunkResult.from_dict(raw)
                self.assertEqual([scoped.frame_ids[0], scoped.frame_ids[-1]], expected)
                self.assertEqual(len(scoped.windows), 1)
                self.assertEqual(scoped.costs.n_passes, 1)
            config = json.loads((root / "features/feature_config.json").read_text())
            self.assertFalse(config["threshold_tuned"])
            self.assertEqual(config["low_confidence_threshold"], .5)

    def test_future_continuation_and_unavailable_64_confidence_cannot_change_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = fixture(root / "pair")
            exporter.export_features(source, root / "before")
            mutate_confidence(source / "branch_48/pass_001.npz", -1e20)
            mutate_confidence(source / "branch_64/pass_000.npz", 1e20)
            # Even a removed old-prefix raw file is irrelevant to the latest-pass view.
            (source / "shared_prefix/pass_000.npz").unlink()
            exporter.export_features(source, root / "after")
            for stage in ("previous_accepted", "standard_pass"):
                self.assertEqual(features(root / "before", stage), features(root / "after", stage))

    def test_changing_each_allowed_pass_changes_only_its_stage_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = fixture(root / "pair")
            exporter.export_features(source, root / "before")
            mutate_confidence(source / "shared_prefix/pass_001.npz", 7.)
            exporter.export_features(source, root / "prefix-changed")
            self.assertNotEqual(features(root / "before", "previous_accepted"), features(root / "prefix-changed", "previous_accepted"))
            self.assertEqual(features(root / "before", "standard_pass"), features(root / "prefix-changed", "standard_pass"))
            mutate_confidence(source / "branch_48/pass_000.npz", 9.)
            exporter.export_features(source, root / "candidate-changed")
            self.assertEqual(features(root / "prefix-changed", "previous_accepted"), features(root / "candidate-changed", "previous_accepted"))
            self.assertNotEqual(features(root / "prefix-changed", "standard_pass"), features(root / "candidate-changed", "standard_pass"))

    def test_only_allowed_raw_passes_are_opened_and_annotations_are_never_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = fixture(root / "pair")
            original = np.load
            opened = []
            def track(path, *args, **kwargs):
                opened.append(Path(path).relative_to(source.resolve()).as_posix())
                self.assertFalse(kwargs.get("allow_pickle", True))
                return original(path, *args, **kwargs)
            with patch.object(exporter.np, "load", track):
                exporter.export_features(source, root / "features")
            self.assertEqual(opened, ["shared_prefix/pass_001.npz", "branch_48/pass_000.npz"])

    def test_missing_real_state_ids_fail_instead_of_using_final_branch_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = fixture(root / "pair")
            events = [json.loads(line) for line in (source / "events.jsonl").read_text().splitlines()]
            del events[2]["output_state_id"]
            (source / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            with self.assertRaisesRegex(ValueError, "missing actual state IDs"):
                exporter.export_features(source, root / "features")
            self.assertEqual(json.loads((root / "features/export.json").read_text())["status"], "failed")

    def test_refuses_overwrite_without_changing_any_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = fixture(root / "pair"); output = root / "features"
            exporter.export_features(source, output)
            before = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
            with self.assertRaises(FileExistsError):
                exporter.export_features(source, output)
            self.assertEqual(before, {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()})


if __name__ == "__main__":
    unittest.main()
