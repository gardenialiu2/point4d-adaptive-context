import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from adaptive_point4d.baseline_export import export_fixed_result
from adaptive_point4d.contracts import ChunkResult
from adaptive_point4d.data import build_manifest, build_ground_truth
from adaptive_point4d.inputs import fixed_windows


def make_run(tmp_path):
    manifest = build_manifest()
    truth = build_ground_truth()
    (tmp_path / "sequence.json").write_text(json.dumps(manifest.to_dict()))
    windows = fixed_windows(len(manifest.frame_ids), 48, 8)
    record = {
        "status": "completed", "dry_run": False, "chunk_size": 48, "overlap": 8,
        "warmup_runs": 1, "runner_commit": "source-revision", "hardware": {"gpu": "test"},
        "input": {"spec": {"sequence_id": manifest.sequence_id},
                  "processed_images_sha256": "images", "query_uv_sha256": "uv", "query_ids_sha256": "ids"},
        "costs": {"tracking_seconds": 3.25, "peak_cuda_allocated_bytes": 8 * 2**20,
                  "peak_cuda_reserved_bytes": 10 * 2**20, "encoder_calls": windows},
    }
    (tmp_path / "run.json").write_text(json.dumps(record))
    np.savez(tmp_path / "tracks.npz", traj=truth.trajectories, conf=np.ones((104, 2)),
             query_uv=np.asarray([q.pixel_xy for q in manifest.queries]),
             query_ids=np.asarray(truth.query_ids), frame_ids=np.arange(104), model_frame_ids=np.arange(104))
    return manifest


def test_shared_contract_roundtrip_keeps_windows_costs_and_identity(tmp_path):
    make_run(tmp_path)
    out = tmp_path / "shared.json"
    result = export_fixed_result(tmp_path, tmp_path / "sequence.json", out)
    loaded = ChunkResult.from_dict(json.loads(out.read_text()))
    assert loaded.frame_ids == list(range(104))
    assert loaded.windows[-1].terminal and loaded.windows[-1].length == 24
    assert loaded.costs.measured and loaded.costs.n_passes == 3
    assert loaded.costs.peak_memory_mb == 8
    assert loaded.costs.runtime_s == 3.25
    np.testing.assert_array_equal(loaded.trajectories_global, result.trajectories_global)
    with pytest.raises(FileExistsError):
        export_fixed_result(tmp_path, tmp_path / "sequence.json", out)


def test_export_rejects_query_reordering(tmp_path):
    make_run(tmp_path)
    p = tmp_path / "sequence.json"
    raw = json.loads(p.read_text())
    raw["queries"].reverse()
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="ordering"):
        export_fixed_result(tmp_path, p, tmp_path / "shared.json")


def test_three_way_baseline_export_requires_explicit_menu_and_version(tmp_path):
    make_run(tmp_path)
    p = tmp_path / "run.json"
    record = json.loads(p.read_text())
    record["chunk_size"] = 32
    record["costs"]["encoder_calls"] = fixed_windows(104, 32, 8)
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="declared action menu"):
        export_fixed_result(tmp_path, tmp_path / "sequence.json", tmp_path / "legacy.json")
    p = tmp_path / "sequence.json"
    manifest = json.loads(p.read_text())
    manifest.update(manifest_version="0.2", lengths=[32, 48, 64])
    p.write_text(json.dumps(manifest))
    result = export_fixed_result(tmp_path, p, tmp_path / "three-way.json")
    assert result.result_version == "0.2" and result.length == 32
    assert result.costs.n_passes == 4
    assert all(w.length == 32 for w in result.windows)


def test_annotation_transform_and_initial_pixel_sampling():
    script = Path(__file__).parents[1] / "scripts/prepare_pointodyssey.py"
    spec = importlib.util.spec_from_file_location("prepare_po_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    E = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]], dtype=float)
    points = np.array([[[1, 2, 3]], [[2, 2, 3]]], dtype=float)
    np.testing.assert_allclose(mod.world_to_camera(points, E), [[[0, 4, 7]], [[0, 5, 7]]])
    pixels = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [.5, .5]])
    a, b = mod.farthest_indices(pixels, 4), mod.farthest_indices(pixels, 4)
    assert len(set(a.tolist())) == 4
    np.testing.assert_array_equal(a, b)
