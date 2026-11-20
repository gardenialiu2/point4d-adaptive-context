"""CPU tests of the GPU correctness gate; these are not Point4D evidence."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_point4d.handoff import Appearance
from adaptive_point4d.inputs import fixed_windows


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_tracker_gpu.py"
spec = importlib.util.spec_from_file_location("verify_tracker_gpu", SCRIPT)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def analytic(frames, queries):
    t = np.arange(frames)[:, None, None]
    n = np.arange(queries)[None, :, None]
    trajectory = np.array([0.1, 0.2, 2.0])[None, None] + t * np.array([0.01, 0.02, -0.001]) + n * 0.01
    confidence = np.broadcast_to(1 + np.arange(frames)[:, None] * 0.01, (frames, queries)).copy()
    return trajectory, confidence


def fixed_runner(model, images, uv, length, overlap):
    trajectory, confidence = analytic(len(images), len(uv))
    return trajectory, confidence, {"encoder_calls": fixed_windows(len(images), length, overlap),
                                     "tracking_seconds": 1.0,
                                     "peak_cuda_allocated_bytes": 0,
                                     "peak_cuda_reserved_bytes": 0}


class AnalyticSession:
    """Independent exact scene with optional state corruption and output jitter."""

    def __init__(self, model, images, uv, overlap=8, *, jitter=0.0, mutate=False):
        self.frame_count, self.n = len(images), len(uv)
        self.calls = 0
        self.jitter, self.mutate = jitter, mutate

    def initial(self, length):
        return self.advance(None, length)

    def advance(self, incoming, length):
        self.calls += 1
        start = 0 if incoming is None else incoming.end_frame - 7
        end = min(start + length, self.frame_count) - 1
        trajectory, confidence = analytic(end + 1, self.n)
        trajectory += self.jitter * self.calls
        appearance = Appearance(np.ones((1, self.n, 2)))
        transform = (1.0, np.eye(3), np.zeros(3))
        chunk = SimpleNamespace(start=start, end=end, length=end - start + 1,
                                requested_length=length, terminal=end - start + 1 < length,
                                input_state_id="initial" if incoming is None else incoming.state_id,
                                pred_local=trajectory[start:].copy(),
                                traj_global=trajectory[start:].copy(),
                                confidence=confidence[start:].copy(),
                                costs={"runtime_s": float(self.calls), "measured": False})
        if incoming is not None:
            # Simulate mutable profiler stats: these must not be treated as a
            # change in the actual incoming predicted state.
            incoming.passes[-1].costs["runtime_s"] += 0.25
            if self.mutate:
                incoming.traj[0, 0, 0] += 5.0
        return SimpleNamespace(state_id=f"new-state-{self.calls}", start_frame=start,
                               end_frame=end, frame_count=self.frame_count, overlap=8,
                               traj=trajectory, conf=confidence, appearance=appearance,
                               transform=transform, overlap_geometry=np.ones((8, 3)),
                               passes=(() if incoming is None else incoming.passes) + (chunk,),
                               is_complete=end == self.frame_count - 1)


def inputs(count=120):
    return np.zeros((count, 4, 6, 3), dtype=np.uint8), np.array([[1, 1], [3, 2]])


def test_full_gate_uses_both_fixed_schedules_both_branch_orders_and_same_seed():
    images, uv = inputs()
    resets = []
    stages = []
    artifacts = {}
    report = {}
    verify.run_checks(None, images, uv, reset_seed=lambda: resets.append(17),
                      fixed_runner=fixed_runner, session_factory=AnalyticSession,
                      report=report, persist=lambda: stages.append(len(report.get("checks", []))),
                      save_arrays=lambda name, arrays: artifacts.update({name: arrays}))
    assert len(resets) == 9 and set(resets) == {17}
    assert [check["status"] for check in report["checks"]] == ["passed"] * 3
    assert report["checks"][0]["expected_windows"] == [
        {"start": 0, "end": 47, "length": 48},
        {"start": 40, "end": 87, "length": 48},
        {"start": 80, "end": 119, "length": 40}]
    branch = report["checks"][-1]
    assert [(a["order"], a["length"]) for a in branch["attempts"]] == [(0, 48), (0, 64), (1, 64), (1, 48)]
    assert branch["incoming_unchanged"]
    assert set(artifacts) == {"fixed_reference_48", "fixed_stateful_48", "fixed_reference_64",
                              "fixed_stateful_64", "branch_incoming", "branch_order_0_length_48",
                              "branch_order_0_length_64", "branch_order_1_length_64", "branch_order_1_length_48"}
    assert len(stages) > 10


def test_small_numeric_jitter_and_different_state_ids_do_not_require_bitwise_equality():
    images, uv = inputs()
    factory = lambda *a, **kw: AnalyticSession(*a, **kw, jitter=1e-6)
    report = verify.run_checks(None, images, uv, reset_seed=lambda: None,
                               fixed_runner=fixed_runner, session_factory=factory)
    branch = report["checks"][-1]
    assert branch["attempts"][0]["state_id"] != branch["attempts"][-1]["state_id"]
    assert branch["comparisons"]["48"]["trajectory"]["max_abs_error"] > 0
    assert branch["status"] == "passed"


def test_failure_keeps_threshold_and_partial_comparison_without_auto_relaxing():
    images, uv = inputs()
    report = {}
    factory = lambda *a, **kw: AnalyticSession(*a, **kw, jitter=0.5)
    with pytest.raises(RuntimeError, match="tolerance exceeded"):
        verify.run_checks(None, images, uv, reset_seed=lambda: None,
                          fixed_runner=fixed_runner, session_factory=factory, report=report)
    assert report["tolerances"]["atol"] == verify.DEFAULT_ATOL
    assert report["tolerances"]["rtol"] == verify.DEFAULT_RTOL
    assert len(report["checks"]) == 1  # A known failed gate stops further GPU work.
    comparison = report["checks"][0]["trajectory"]
    assert comparison["tolerance_violations"] > 0 and comparison["max_abs_error"] >= 0.5
    assert report["checks"][0]["status"] == "failed"


def test_mutating_shared_prediction_fails_even_when_returned_output_is_correct():
    images, uv = inputs()
    report = {}
    factory = lambda *a, **kw: AnalyticSession(*a, **kw, mutate=True)
    with pytest.raises(RuntimeError, match="mutated the shared input"):
        verify.run_checks(None, images, uv, reset_seed=lambda: None,
                          fixed_runner=fixed_runner, session_factory=factory, report=report)
    assert [c["status"] for c in report["checks"][:2]] == ["passed", "passed"]
    assert report["checks"][-1]["attempts"][0]["incoming_unchanged"] is False


def test_wrong_encoder_windows_fail_before_stateful_trial():
    images, uv = inputs()
    report = {}

    def wrong_windows(*args):
        trajectory, confidence, costs = fixed_runner(*args)
        costs["encoder_calls"][1]["start"] += 1
        return trajectory, confidence, costs

    def forbidden_factory(*args, **kwargs):
        raise AssertionError("Do not keep running after a wrong upstream schedule")

    with pytest.raises(RuntimeError, match="upstream encoded windows"):
        verify.run_checks(None, images, uv, reset_seed=lambda: None, fixed_runner=wrong_windows,
                          session_factory=forbidden_factory, report=report)
    assert report["checks"][0]["reference_windows"] != report["checks"][0]["expected_windows"]


def test_nonfinite_shape_and_zero_reference_error_metrics_remain_json_safe():
    bad = verify.compare_arrays([0, 1, np.nan], [0.01, 1, 2], atol=1e-4, rtol=1e-3)
    assert not bad["passed"] and bad["nonfinite_pairs"] == 1
    assert bad["tolerance_violations"] == 1
    assert bad["max_abs_error"] == 0.01
    json.dumps(bad, allow_nan=False)
    mismatch = verify.compare_arrays(np.zeros((2, 3)), np.zeros((2, 4)), atol=0, rtol=0)
    assert mismatch["failure"] == "shape_mismatch"


def test_cli_refuses_overwrite_and_preserves_failed_run_before_any_model_load(tmp_path, monkeypatch):
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "sentinel.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        verify.main(["--manifest", str(tmp_path / "missing.json"), "--output", str(existing)])
    assert list(existing.iterdir()) == [existing / "sentinel.txt"]

    called = []
    monkeypatch.setattr(verify, "load_frozen", lambda *args: called.append(args))
    images, uv = inputs(88)
    monkeypatch.setattr(verify, "load_inputs", lambda path: (images, uv, np.array([0, 1]), np.arange(88), {}))
    out = tmp_path / "short"
    with pytest.raises(ValueError, match="104 selected frames"):
        verify.main(["--manifest", "not-read.json", "--output", str(out)])
    record = json.loads((out / "run.json").read_text())
    assert record["status"] == "failed" and record["model_load_count"] == 0
    assert record["error_type"] == "ValueError" and not called
    assert not record["artifacts"]


def test_explicit_three_way_menu_checks_fixed32_and_both_three_way_branch_orders():
    images, uv = inputs()
    resets = []
    report = verify.run_checks(None, images, uv, reset_seed=lambda: resets.append(0),
                               lengths=(32, 48, 64), fixed_runner=fixed_runner,
                               session_factory=AnalyticSession)
    assert report["lengths"] == [32, 48, 64]
    assert [c["name"] for c in report["checks"]] == [
        "upstream_vs_stateful_fixed_32", "upstream_vs_stateful_fixed_48",
        "upstream_vs_stateful_fixed_64", "branch_order_from_same_predicted_snapshot"]
    assert all(c["status"] == "passed" for c in report["checks"])
    branch = report["checks"][-1]
    assert branch["candidate_orders"] == [[32, 48, 64], [64, 48, 32]]
    assert [a["length"] for a in branch["attempts"]] == [32, 48, 64, 64, 48, 32]
    assert branch["attempts"][0]["windows"] == [
        {"start": 0, "end": 47, "length": 48}, {"start": 40, "end": 71, "length": 32}]
    assert branch["incoming_unchanged"] and set(branch["comparisons"]) == {"32", "48", "64"}
    assert len(resets) == 13
    assert report["tolerances"]["atol"] == verify.DEFAULT_ATOL
    assert report["tolerances"]["rtol"] == verify.DEFAULT_RTOL


def test_menu_specific_minimum_keeps_legacy104_and_allows32_48_at88():
    assert verify.minimum_frames((48, 64)) == verify.MIN_FRAMES == 104
    assert verify.minimum_frames((32, 48, 64)) == 104
    assert verify.minimum_frames((32, 48)) == 88
    images, uv = inputs(88)
    report = verify.run_checks(None, images, uv, reset_seed=lambda: None,
                               lengths=(32, 48), fixed_runner=fixed_runner,
                               session_factory=AnalyticSession)
    assert all(c["status"] == "passed" for c in report["checks"])
    with pytest.raises(ValueError, match="104 frames"):
        verify.run_checks(None, images, uv, reset_seed=lambda: None,
                          fixed_runner=fixed_runner, session_factory=AnalyticSession)


@pytest.mark.parametrize("menu", [(), (32, 32), (16, 48), (True, 48), (32.0, 48)])
def test_invalid_menus_are_rejected_before_any_inference(menu):
    images, uv = inputs()
    calls = []
    with pytest.raises(ValueError, match="duplicate-free menu"):
        verify.run_checks(None, images, uv, reset_seed=lambda: calls.append(1), lengths=menu,
                          fixed_runner=fixed_runner, session_factory=AnalyticSession)
    assert not calls


def test_baseline_cli_accepts32_with_correct_windows_without_loading_a_model(tmp_path):
    import cv2

    frames = tmp_path / "frames"
    frames.mkdir()
    for index in range(41):
        assert cv2.imwrite(str(frames / f"{index:03}.png"), np.full((4, 6, 3), index, np.uint8))
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "sequence_id": "cpu-cli-32", "input": "frames",
        "image_hw": [4, 6], "max_frames": 41,
        "queries": {"type": "explicit", "uv": [[1, 1]], "ids": ["p0"]}}))
    out = tmp_path / "dry32"
    script = SCRIPT.with_name("run_baseline.py")
    subprocess.run([sys.executable, str(script), "--manifest", str(manifest), "--output", str(out),
                    "--chunk-size", "32", "--dry-run"], check=True, capture_output=True, text=True)
    record = json.loads((out / "run.json").read_text())
    assert record["status"] == "inputs_validated_no_inference" and record["chunk_size"] == 32
    assert record["planned_windows"] == [
        {"start": 0, "end": 31, "length": 32}, {"start": 24, "end": 40, "length": 17}]
    assert not (out / "tracks.npz").exists()
