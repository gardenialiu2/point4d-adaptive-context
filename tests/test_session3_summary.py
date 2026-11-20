"""Session-3 summary checks with constructed JSON receipts, never GPU/data files."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("summarize_session3", ROOT / "scripts/summarize_session3.py")
summary = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(summary)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def windows(start, length):
    result = []
    while True:
        end = min(start + length - 1, 199)
        result.append({"start": start, "end": end, "length": end - start + 1})
        if end == 199: return result
        start = end - 7


def baseline_cost(length):
    calls = windows(0, length)
    return {"tracking_seconds": len(calls) / 10, "peak_cuda_allocated_bytes": 2**30,
            "peak_cuda_reserved_bytes": 2 * 2**30, "encoder_calls": calls,
            "encoded_frames": sum(chunk["length"] for chunk in calls), "handoff_count": len(calls) - 1}


def passes(start, length):
    result = []; desired = length
    while True:
        end = min(start + desired - 1, 199); span = end - start + 1
        result.append({"start": start, "end": end, "model_start": start, "model_end": end,
            "length": span, "terminal": span < desired, "raw_output": "raw-files-intentionally-absent.npz",
            "costs": {"runtime_s": 1., "n_passes": 1, "encoded_frames": span,
                      "peak_cuda_allocated_bytes": 2**30, "peak_cuda_reserved_bytes": 2 * 2**30, "measured": True}})
        if end == 199: return result
        start, desired = end - 7, 48


def cost_record(items):
    return {"runtime_s": float(len(items)), "n_passes": len(items), "peak_memory_mb": 1024.,
            "measured": True, "flops": None}


def fixture(root):
    execution = {"status": "completed", "source_only_no_training": True,
        "executed_commit": "constructed-test-receipt-not-GPU-results",
        "clips": [{"key": "robot"}, {"key": "human"}], "baselines": [], "triples": [], "commands": []}
    for clip in ("robot", "human"):
        execution["commands"].append({"name": clip + "-gpu-correctness", "status": "completed",
            "returncode": 0, "gpu_inference": True, "wall_seconds": 30., "log": "logs/correctness.log"})
        for length in (32, 48, 64):
            relative = f"baselines/{clip}/fixed{length}"; folder = root / relative
            run = {"status": "completed", "dry_run": False, "chunk_size": length, "overlap": 8,
                "warmup_runs": 1, "warmup_costs": baseline_cost(length), "costs": baseline_cost(length),
                "model_loading_seconds": 2., "frame_count": 200, "query_count": 2}
            score = {"split": "train", "measured_costs": True,
                     "score": {"epe": 1 / length, "n_valid": 400, "n_missing_pred": 0,
                               "apd_percent": {"0.1": 100.}}}
            write(folder / "run.json", run); write(folder / "score.json", score)
            execution["baselines"].append({"clip": clip, "length": length, "output": relative,
                                           "run": copy.deepcopy(run), "score": copy.deepcopy(score)})
            execution["commands"].append({"name": f"{clip}-fixed{length}", "status": "completed", "returncode": 0,
                "gpu_inference": True, "wall_seconds": 10., "log": "logs/baseline.log"})
        for index, boundary in enumerate((40, 80, 120)):
            relative = f"triples/{clip}/boundary-{boundary:03d}"; folder = root / relative
            prefix_count = index + 1; scoring = list(range(88 + 40 * index, 200))
            ledger = {"shared_prefix": []}
            for number in range(prefix_count):
                ledger["shared_prefix"].append(passes(number * 40, 48)[0])
            run = {"status": "completed", "dry_run": False, "prefix_chunks": prefix_count,
                "candidate_start_frame": boundary, "incoming_state_id": f"{clip}-state-{boundary}",
                "scoring_frame_ids": scoring, "endpoint_frame": 199, "model_loading_seconds": 2.,
                "sequence_manifest": {"sequence_id": clip, "scene_family_id": clip + "-family",
                                      "queries": [{"query_id": "q0"}, {"query_id": "q1"}]},
                "shared_prefix_costs": cost_record(ledger["shared_prefix"])}
            errors = {str(length): .3 for length in (32, 48, 64)}
            errors[str((32, 48, 64)[index])] = .1
            if clip == "human":
                errors = {"32": .3, "48": .2, "64": .1} if index == 0 else {"32": .1, "48": .1, "64": .3} if index == 1 else {"32": 0., "48": 0., "64": 0.}
            eligible = [] if clip == "human" and index == 2 else [32, 48, 64]
            winners = [length for length in eligible if errors[str(length)] == min(errors[str(x)] for x in eligible)] if eligible else []
            score = {"split": "train", "measured_costs": True, "sequence_id": clip,
                "triple_id": f"{clip}-{boundary}", "incoming_state_id": run["incoming_state_id"],
                "scoring_frame_ids": scoring, "endpoint_frame": 199, "query_ids": ["q0", "q1"],
                "hindsight_is_diagnostic": True, "hindsight_eligible_lengths": eligible,
                "hindsight_best_lengths": winners,
                "hindsight_choice": str(winners[0]) if len(winners) == 1 else "tie" if winners else "unknown",
                "branch_coverage": {}, "costs": {}, "scores": {}}
            for length in (32, 48, 64):
                ledger[f"branch_{length}"] = passes(boundary, length)
                cost = cost_record(ledger[f"branch_{length}"])
                run[f"branch_{length}_costs"] = cost
                score["costs"][str(length)] = cost
                score[f"error_{length}"] = errors[str(length)]
                valid = len(scoring) * 2; missing = 0 if eligible else valid - 1
                score["branch_coverage"][str(length)] = {
                    "n_valid_annotations": valid, "n_missing_predictions": missing,
                    "n_nonfinite_scoring_predictions": missing, "valid_annotation_coverage": (valid - missing) / valid,
                    "hindsight_eligible": bool(eligible), "ineligibility_reasons": [] if eligible else ["incomplete"]}
                score["scores"][str(length)] = {"epe": errors[str(length)], "n_valid": valid, "n_missing_pred": missing}
            run["triple_collection_runtime_s"] = run["shared_prefix_costs"]["runtime_s"] + sum(
                run[f"branch_{length}_costs"]["runtime_s"] for length in (32, 48, 64))
            # Distinct real timing scopes: journal/snapshot overhead, then loading/preparation/serialization.
            run["collection_wall_seconds_including_snapshot_and_journal_overhead"] = run["triple_collection_runtime_s"] + .5
            run["end_to_end_seconds"] = run["collection_wall_seconds_including_snapshot_and_journal_overhead"] + run["model_loading_seconds"] + .25
            record = {key: score[key] for key in ("triple_id", "incoming_state_id", "query_ids", "scoring_frame_ids", "endpoint_frame")}
            for name, value in (("run.json", run), ("score.json", score), ("pass_ledger.json", ledger), ("triple_record.json", record)):
                write(folder / name, value)
            execution["triples"].append({"clip": clip, "boundary": boundary, "output": relative, "score": copy.deepcopy(score)})
            execution["commands"].append({"name": f"{clip}-triple{prefix_count}", "status": "completed", "returncode": 0,
                "gpu_inference": True, "wall_seconds": 20., "log": "logs/triple.log"})
    write(root / "execution.json", execution)
    return execution


class SessionSummaryTest(unittest.TestCase):
    def test_actual_json_scores_cost_scopes_winner_counts_and_overlap_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root)
            result = summary.summarize(root)
            self.assertEqual(result["scope"]["development_scene_count"], 2)
            self.assertEqual(result["scope"]["overlapping_diagnostic_rows"], 6)
            self.assertFalse(result["scope"]["held_out_evaluation"])
            self.assertFalse(result["scope"]["scheduler_trained"])
            self.assertEqual(result["diagnostic_winner_counts_per_clip"]["robot"], {"32": 1, "48": 1, "64": 1, "tie": 0, "unknown": 0})
            self.assertEqual(result["diagnostic_winner_counts_per_clip"]["human"], {"32": 0, "48": 0, "64": 1, "tie": 1, "unknown": 1})
            totals = result["cost_totals"]
            self.assertEqual(totals["baseline_tracking"]["n_passes"], 34)
            self.assertEqual(totals["baseline_warmup"]["n_passes"], 34)
            self.assertEqual(totals["recomputed_shared_prefixes"]["n_passes"], 12)
            self.assertEqual(totals["comparison_passes_including_warmup"]["n_passes"], 140)
            self.assertEqual(totals["all_gpu_command_wall_seconds_including_correctness_gates"], 240.)
            self.assertEqual(totals["triple_measured_pass_runtime_seconds"], 72.)
            self.assertEqual(totals["triple_collection_wall_seconds_including_snapshot_and_journal_overhead"], 75.)
            self.assertEqual(totals["triple_end_to_end_seconds"], 88.5)
            self.assertEqual(result["triples"][0]["triple_collection_runtime_s"], 14.)
            self.assertEqual(result["triples"][0]["collection_wall_seconds_including_snapshot_and_journal_overhead"], 14.5)
            self.assertEqual(result["triples"][0]["end_to_end_seconds"], 16.75)
            self.assertIsNone(totals["flops"])
            self.assertEqual(result["triples"][0]["scoring_frame_ids"], list(range(88, 200)))
            self.assertEqual(result["triples"][1]["scoring_frame_ids"], list(range(128, 200)))
            self.assertTrue(all(not Path(item["path"]).is_absolute() for row in result["triples"] for item in row["provenance"]))

    def test_partial_execution_and_failed_child_run_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); execution = fixture(root)
            execution["status"] = "started"; write(root / "execution.json", execution)
            with self.assertRaisesRegex(ValueError, "must be completed"): summary.summarize(root)
            execution["status"] = "completed"; write(root / "execution.json", execution)
            run_path = root / "triples/robot/boundary-040/run.json"
            run = json.loads(run_path.read_text()); run["status"] = "failed"; write(run_path, run)
            with self.assertRaisesRegex(ValueError, "completed inference run"): summary.summarize(root)

    def test_prefix_cost_cannot_disappear_or_differ_from_actual_pass_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root)
            path = root / "triples/robot/boundary-080/pass_ledger.json"
            ledger = json.loads(path.read_text()); ledger["shared_prefix"][0]["costs"]["runtime_s"] = 100.
            write(path, ledger)
            with self.assertRaisesRegex(ValueError, "costs differ"): summary.summarize(root)

    def test_declared_collection_pass_runtime_must_equal_prefix_and_all_branches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root)
            path = root / "triples/robot/boundary-040/run.json"
            run = json.loads(path.read_text()); run["triple_collection_runtime_s"] += 1.
            write(path, run)
            with self.assertRaisesRegex(ValueError, "pass runtime sum differs"):
                summary.summarize(root)

    def test_incomplete_branch_cannot_be_repeated_as_a_hindsight_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); execution = fixture(root)
            entry = execution["triples"][-1]; score = entry["score"]
            score["hindsight_choice"] = "32"; score["hindsight_best_lengths"] = [32]
            write(root / entry["output"] / "score.json", score); write(root / "execution.json", execution)
            with self.assertRaisesRegex(ValueError, "winners differ"): summary.summarize(root)

    def test_only_metadata_json_is_read_no_gt_npz_images_or_weights_needed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root)
            original = summary._read; opened = []
            def read(path):
                opened.append(path.name)
                self.assertIn(path.name, {"execution.json", "run.json", "score.json", "pass_ledger.json", "triple_record.json"})
                return original(path)
            with patch.object(summary, "_read", read): result = summary.summarize(root)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(opened), 37)

    def test_cli_refuses_overwrite_and_preserves_completed_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root); output = root / "summary.json"
            argv = ["--session-output", str(root), "--out", str(output)]
            summary.main(argv); before = output.read_bytes()
            with self.assertRaises(FileExistsError): summary.main(argv)
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__": unittest.main()
