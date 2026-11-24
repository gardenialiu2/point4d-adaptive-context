"""The rollout table reports measured files and leaves missing policies empty."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    GROUND_TRUTH_VERSION,
    ChunkResult,
    ChunkWindow,
    CostRecord,
    GroundTruth,
)
from adaptive_point4d.rollout_scores import score_rollouts, write_error_runtime_plot

ROOT = Path(__file__).resolve().parents[1]


def _truth(sequence: str, folder: Path) -> None:
    frames = [0, 1, 2, 3]
    trajectory = np.zeros((4, 1, 3))
    trajectory[:, 0, 0] = 1.0
    ground_truth = GroundTruth(
        GROUND_TRUTH_VERSION, sequence, "frame0_camera", frames, ["p0"],
        trajectory, np.ones((4, 1), dtype=bool), np.ones((4, 1), dtype=bool),
    )
    (folder / "ground_truth.json").write_text(json.dumps(ground_truth.to_dict()))


def _result(sequence: str, folder: Path, name: str, shift: float, runtime: float, allocated: int) -> None:
    frames = [0, 1, 2, 3]
    trajectory = np.zeros((4, 1, 3))
    trajectory[:, 0, 0] = 1.0 - shift
    trajectory[:, 0, 1] = shift
    result = ChunkResult(
        "0.1", sequence, "state", name, 4, 8, 0, 3, True, frames, ["p0"],
        trajectory, np.ones((4, 1)), [ChunkWindow(0, 3, 4, "fixed", True)],
        CostRecord(runtime, None, allocated / 2**20, 1, True, "fixture"),
        "frame0_camera", "incoming",
    )
    (folder / "chunk_result.json").write_text(json.dumps(result.to_dict()))
    (folder / "run.json").write_text(json.dumps({
        "costs": {
            "runtime_s": runtime,
            "peak_cuda_allocated_bytes": allocated,
            "peak_cuda_reserved_bytes": allocated + 1024**3,
        }
    }))


def _index(root: Path) -> dict:
    rollouts = []
    specs = [
        ("fixed_48", "clip-a", 0, 0.0, 10.0),
        ("fixed_48", "clip-a", 1, 0.0, 30.0),
        ("fixed_64", "clip-a", 0, 1.0, 12.0),
        ("fixed_48", "clip-b", 0, 0.0, 10.0),
        ("fixed_64", "clip-b", 0, 1.0, 40.0),
    ]
    for policy, sequence, repeat, shift, runtime in specs:
        folder = root / policy / f"{sequence}-{repeat}"
        folder.mkdir(parents=True)
        _truth(sequence, folder)
        _result(sequence, folder, policy, shift, runtime, (1 if policy == "fixed_48" else 2) * 1024**3)
        rollouts.append({
            "policy": policy,
            "sequence_id": sequence,
            "split": "test",
            "status": "completed",
            "repeat_id": repeat,
            "chunk_result": str(folder / "chunk_result.json"),
            "ground_truth": str(folder / "ground_truth.json"),
            "run": str(folder / "run.json"),
        })
    rollouts.append({
        "policy": "learned_direct",
        "sequence_id": "clip-a",
        "split": "test",
        "status": "oom",
        "repeat_id": 0,
    })
    return {
        "split": "test",
        "reference_policy": "fixed_48",
        "rollouts": rollouts,
        "hindsight_rows": [{
            "sequence_id": "clip-a",
            "split": "train",
            "error_32": 1.0,
            "error_48": 0.8,
            "error_64": 0.05,
            "error_80": 0.4,
            "error_96": 0.3,
            "error_128": 0.2,
        }],
    }


def test_scores_compare_with_fixed_48_and_leave_hindsight_separate(tmp_path: Path):
    summary = score_rollouts(_index(tmp_path), tmp_path)
    fixed = summary["policies"]["fixed_48"]
    longer = summary["policies"]["fixed_64"]
    learned = summary["policies"]["learned_direct"]
    assert summary["selects_policy"] is False
    assert fixed["videos"]["clip-a"]["median_runtime_s"] == 20
    assert fixed["mean_epe_m"] == 0
    assert math.isclose(longer["mean_epe_m"], math.sqrt(2))
    assert math.isclose(longer["runtime_ratio_vs_reference"], 52 / 30)
    assert fixed["max_peak_allocated_gib"] == 1
    assert longer["max_peak_reserved_gib"] == 3
    assert learned["mean_epe_m"] is None
    assert learned["failure_count"] == 1
    assert learned["n_videos_scored"] == 0
    assert "learned_direct" not in {point["policy"] for point in summary["plot_points"]}
    hindsight = summary["hindsight_one_step"]
    assert hindsight["diagnostic_only"] is True
    assert hindsight["not_a_rollout"] is True
    assert hindsight["sequences"]["clip-a"]["length_counts"]["64"] == 1
    assert hindsight["mean_best_error_m"] == 0.05
    plot = tmp_path / "error-runtime.svg"
    write_error_runtime_plot(summary, plot)
    text = plot.read_text()
    assert text.startswith("<svg")
    assert "fixed_48" in text and "fixed_64" in text
    assert "learned_direct" not in text


def test_script_writes_the_summary_without_inventing_a_learned_score(tmp_path: Path):
    index = _index(tmp_path)
    index["rollouts"] = [item for item in index["rollouts"] if item["policy"] != "learned_direct"]
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(index))
    out = tmp_path / "summary.json"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "score_rollouts.py"),
         "--index", str(index_path), "--out", str(out), "--plot", str(tmp_path / "plot.svg")],
        check=True, text=True, capture_output=True,
    )
    assert '"learned_direct_mean_epe_m": null' in completed.stdout
    summary = json.loads(out.read_text())
    assert "learned_direct" not in summary["policies"]
    assert summary["selects_policy"] is False
