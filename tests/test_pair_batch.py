"""Finite-batch scheduling, subprocess, cost, and failure-preservation checks."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("collect_pair_batch", ROOT / "scripts/collect_pair_batch.py")
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


FAKE_COLLECTOR = r'''
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['manifest','sequence-manifest','output','pair-id','prefix-chunks','endpoint-frame','scoring-start-frame','seed','upstream-root','checkpoint']:
 p.add_argument('--'+key)
p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
spec=json.loads(Path(a.manifest).read_text())
failure=spec.get('fail_validation',False) if a.dry_run else spec.get('fail_collection',False)
endpoint=int(a.endpoint_frame); score=int(a.scoring_start_frame); prefix=int(a.prefix_chunks)
r={'status':'failed' if failure else 'inputs_validated_no_inference' if a.dry_run else 'completed',
   'source_frame_ids':list(range(endpoint+1)), 'processed_execution_images_sha256':'same-processed-input',
   'sequence_manifest':{'sequence_id':'unit','queries':['p0']},
   'candidate_start_frame':40*prefix,'endpoint_frame':endpoint,
   'scoring_frame_ids':list(range(score,endpoint+1))}
def cost(runtime,n): return {'runtime_s':runtime,'n_passes':n,'peak_memory_mb':48.,'flops':None,'measured':True}
if not a.dry_run:
 r.update(shared_prefix_costs=cost(2.*prefix,prefix),branch_48_costs=cost(3.,2),
          branch_64_costs=cost(4.,2),model_loading_seconds=5.)
 if spec.get('omit_prefix_cost'):
  r.pop('shared_prefix_costs')
 if failure:
  events=[{'event':'pass_completed','stage':'shared_prefix','costs':{'runtime_s':2.,'n_passes':1,'peak_cuda_allocated_bytes':48*2**20,'measured':True}},
          {'event':'pass_completed','stage':'branch_48','costs':{'runtime_s':3.,'n_passes':2,'peak_cuda_allocated_bytes':48*2**20,'measured':True}},
          {'event':'pass_failed','stage':'branch_64','wall_seconds':.25,'error_type':'RuntimeError','error':'simulated failure'}]
  (out/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
(out/'request.json').write_text(json.dumps(vars(a)))
(out/'run.json').write_text(json.dumps(r))
raise SystemExit(3 if failure else 0)
'''


def fixture(folder, count=3, *, failures=None):
    folder = Path(folder)
    declarations = []
    for index in range(count):
        input_file = folder / f"runner {index}.json"
        input_file.write_text(json.dumps((failures or {}).get(index, {})))
        sequence_file = folder / f"sequence {index}.json"
        sequence_file.write_text("{}")
        declarations.append({"manifest": input_file.name, "sequence_manifest": sequence_file.name,
                             "prefix_chunks": index + 1, "endpoint_frame": 199,
                             "scoring_start_frame": 88 + 40 * index,
                             "pair_id": f"pair-{index}", "output": f"boundary-{index}"})
    source = folder / "declared batch.json"
    source.write_text(json.dumps({"schema_version": 1, "pairs": declarations}))
    collector = folder / "fake collector.py"
    collector.write_text(FAKE_COLLECTOR)
    return source, collector


class BatchTest(unittest.TestCase):
    def test_input_paths_resolve_from_batch_file_and_output_paths_are_safe_leaves(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = fixture(directory)
            plan = batch.load_plan(path, 3)
            self.assertEqual(plan["pairs"][0]["manifest"], str((Path(directory) / "runner 0.json").resolve()))
            self.assertEqual(plan["pairs"][0]["output"], "boundary-0")
            raw = json.loads(path.read_text())
            for leaf in ("../escape", "/absolute", "nested/path", ".hidden", "validation", "logs"):
                with self.subTest(leaf=leaf):
                    raw["pairs"][0]["output"] = leaf
                    path.write_text(json.dumps(raw))
                    with self.assertRaises(ValueError):
                        batch.load_plan(path, 3)

    def test_hard_pair_cap_duplicates_and_invalid_plans_fail_before_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = fixture(directory)
            with self.assertRaisesRegex(ValueError, "max-pairs=2"):
                batch.load_plan(path, 2)
            raw = json.loads(path.read_text())
            raw["pairs"][1]["pair_id"] = raw["pairs"][0]["pair_id"]
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "unique"):
                batch.load_plan(path, 3)
            raw["pairs"][1]["pair_id"] = "different"
            raw["pairs"][1]["prefix_chunks"] = True
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "prefix_chunks"):
                batch.load_plan(path, 3)

    def test_real_subprocess_preserves_literal_arguments_and_charges_every_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory, 2)
            raw = json.loads(path.read_text())
            raw["pairs"][0]["pair_id"] = "literal ; $(touch NO_SUCH_FILE)"
            path.write_text(json.dumps(raw))
            plan = batch.load_plan(path, 2)
            output = Path(directory) / "results with spaces"
            state = batch.run_batch(plan, output, collector_script=collector)
            self.assertEqual(state["status"], "completed")
            request = json.loads((output / "boundary-0/request.json").read_text())
            self.assertEqual(request["pair_id"], raw["pairs"][0]["pair_id"])
            self.assertFalse((ROOT / "NO_SUCH_FILE").exists())
            costs = state["costs"]
            self.assertEqual(costs["shared_prefix"]["n_passes"], 3)
            self.assertEqual(costs["shared_prefix"]["runtime_s"], 6.)
            self.assertEqual(costs["completed_pass_runtime_s"], 20.)
            self.assertEqual(costs["completed_pass_count"], 11)
            self.assertEqual(costs["model_loading_seconds"], 10.)
            self.assertTrue((output / "plan.json").is_file())
            self.assertTrue((output / "events.jsonl").is_file())

    def test_validation_failure_prevents_all_gpu_collection_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory, failures={1: {"fail_validation": True}})
            output = Path(directory) / "results"
            state = batch.run_batch(batch.load_plan(path, 3), output, collector_script=collector)
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["phase"], "validation")
            self.assertFalse((output / "boundary-0").exists())
            self.assertFalse((output / "validation/boundary-2").exists())
            self.assertEqual(state["costs"]["completed_pass_count"], 0)

    def test_later_failure_keeps_prior_results_and_partial_pass_costs(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory, failures={1: {"fail_collection": True}})
            output = Path(directory) / "results"
            state = batch.run_batch(batch.load_plan(path, 3), output, collector_script=collector)
            self.assertEqual(state["status"], "failed")
            self.assertTrue((output / "boundary-0/run.json").is_file())
            self.assertTrue((output / "boundary-1/events.jsonl").is_file())
            self.assertFalse((output / "boundary-2").exists())
            self.assertEqual(state["pairs"][2]["status"], "pending")
            # First pair: 2+3+4; failed second: journaled 2+3, not its unexecuted 64 cost.
            self.assertEqual(state["costs"]["completed_pass_runtime_s"], 14.)
            self.assertEqual(state["costs"]["completed_pass_count"], 8)
            self.assertEqual(state["costs"]["failed_pass_wall_seconds"], .25)
            self.assertEqual(len(state["costs"]["failed_pass_attempts"]), 1)

    def test_dry_run_never_dispatches_a_collection_command(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory)
            output = Path(directory) / "results"
            state = batch.run_batch(batch.load_plan(path, 3), output, dry_run=True,
                                    collector_script=collector)
            self.assertEqual(state["status"], "inputs_validated_no_inference")
            for entry in state["pairs"]:
                self.assertIn("--dry-run", entry["validation_command"])
                self.assertNotIn("collection_command", entry)
                self.assertFalse((output / entry["output"]).exists())

    def test_completed_child_cannot_hide_its_prefix_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory, 1, failures={0: {"omit_prefix_cost": True}})
            output = Path(directory) / "results"
            state = batch.run_batch(batch.load_plan(path, 1), output, collector_script=collector)
            self.assertEqual(state["status"], "failed")
            self.assertIn("omitted shared_prefix costs", state["error"])
            self.assertEqual(state["pairs"][0]["status"], "failed")
            self.assertEqual(state["costs"]["unaccounted_cost_records"][0]["stage"], "shared_prefix")

    def test_between_job_deadline_retains_completed_pair_without_starting_next(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory, 2)
            output = Path(directory) / "results"
            elapsed = [0.]
            original_execute = batch._execute
            def execute(argv, log_path):
                result = original_execute(argv, log_path)
                if "--dry-run" not in argv:
                    elapsed[0] += 10.
                return result
            with patch.object(batch, "_execute", execute):
                state = batch.run_batch(batch.load_plan(path, 2), output, max_wall_seconds=5.,
                                        collector_script=collector, clock=lambda: elapsed[0])
            self.assertEqual(state["status"], "deadline_reached")
            self.assertEqual(state["pairs"][0]["status"], "completed")
            self.assertEqual(state["pairs"][1]["status"], "pending")
            self.assertFalse((output / "boundary-1").exists())
            self.assertEqual(state["costs"]["completed_pass_runtime_s"], 9.)

    def test_changed_manifest_after_prevalidation_is_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory, 1)
            plan = batch.load_plan(path, 1)
            original_execute = batch._execute
            def execute(argv, log_path):
                result = original_execute(argv, log_path)
                if "--dry-run" in argv:
                    Path(plan["pairs"][0]["manifest"]).write_text('{"changed":true}')
                return result
            with patch.object(batch, "_execute", execute):
                state = batch.run_batch(plan, Path(directory) / "results", collector_script=collector)
            self.assertEqual(state["status"], "failed")
            self.assertIn("changed after the plan", state["error"])
            self.assertNotIn("collection_command", state["pairs"][0])

    def test_existing_batch_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path, collector = fixture(directory)
            output = Path(directory) / "existing"
            output.mkdir()
            marker = output / "run.json"
            marker.write_text("preserve me")
            with self.assertRaises(FileExistsError), patch.object(batch, "_execute") as execute:
                batch.run_batch(batch.load_plan(path, 3), output, collector_script=collector)
            self.assertEqual(marker.read_text(), "preserve me")
            execute.assert_not_called()

    def test_dry_run_uses_current_collector_and_validates_actual_frame_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rgbs = folder / "rgbs"
            rgbs.mkdir()
            for index in range(112):
                self.assertTrue(cv2.imwrite(str(rgbs / f"{index:04d}.png"),
                                           np.zeros((4, 6, 3), dtype=np.uint8)))
            runner = {"schema_version": 1, "sequence_id": "batch-unit", "input": "rgbs",
                      "start_frame": 0, "frame_step": 1, "max_frames": 112, "image_hw": [4, 6],
                      "queries": {"type": "explicit", "uv": [[1., 1.]], "ids": ["q0"]}}
            sequence = {"manifest_version": "0.1", "sequence_id": "batch-unit", "scene_family_id": "unit",
                        "split": "train", "condition": "no_occlusion", "example_origin": "synthetic_fixture",
                        "frame_ids": list(range(112)), "sampling_stride": 1, "input_height": 4,
                        "input_width": 6, "queries": [{"query_id": "q0", "pixel_xy": [1., 1.], "object_id": "box"}],
                        "annotation_path": "MUST_NOT_BE_OPENED.json", "coordinate_frame": "frame0_camera",
                        "overlap": 8, "lengths": [48, 64]}
            (folder / "runner.json").write_text(json.dumps(runner))
            (folder / "sequence.json").write_text(json.dumps(sequence))
            declaration = {"schema_version": 1, "pairs": [{"manifest": "runner.json", "sequence_manifest": "sequence.json",
                "prefix_chunks": 1, "endpoint_frame": 111, "scoring_start_frame": 88, "pair_id": "unit", "output": "b1"}]}
            path = folder / "batch.json"
            path.write_text(json.dumps(declaration))
            output = folder / "results"
            state = batch.run_batch(batch.load_plan(path, 1), output, dry_run=True)
            self.assertEqual(state["status"], "inputs_validated_no_inference")
            child = state["pairs"][0]["validation_run"]
            self.assertEqual(child["candidate_start_frame"], 40)
            self.assertEqual(child["source_frame_ids"], list(range(112)))
            sequence["frame_ids"] = list(range(1, 113))
            (folder / "sequence.json").write_text(json.dumps(sequence))
            failed = batch.run_batch(batch.load_plan(path, 1), folder / "mismatch", dry_run=True)
            self.assertEqual(failed["status"], "failed")
            self.assertIn("frame IDs differ", failed["pairs"][0]["validation_run"]["error"])


if __name__ == "__main__":
    unittest.main()
