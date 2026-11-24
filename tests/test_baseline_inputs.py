import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from adaptive_point4d.inputs import fixed_windows, load_inputs


@pytest.fixture
def manifest(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for index in range(10):
        image = np.zeros((12, 16, 3), dtype=np.uint8)
        image[..., 2] = index * 10
        assert cv2.imwrite(str(frames / f"{index:03}.png"), image)
    spec = {"schema_version": 1, "sequence_id": "fixture", "input": "frames",
            "start_frame": 1, "frame_step": 2, "max_frames": 3, "image_hw": [12, 16],
            "queries": {"type": "explicit", "uv": [[4, 5], [8, 9]], "ids": [42, 17]}}
    path = tmp_path / "sequence.json"
    path.write_text(json.dumps(spec))
    return path


def test_source_frame_ids_query_identity_and_rgb_are_preserved(manifest):
    images, uv, ids, frames, info = load_inputs(manifest)
    np.testing.assert_array_equal(frames, [1, 3, 5])
    np.testing.assert_array_equal(ids, [42, 17])
    np.testing.assert_array_equal(uv, [[4, 5], [8, 9]])
    np.testing.assert_array_equal(images[:, 0, 0, 0], [10, 30, 50])
    assert len(info["processed_images_sha256"]) == 64


def test_mask_keeps_original_grid_ids(manifest):
    spec = json.loads(manifest.read_text())
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[5, 9] = 255
    assert cv2.imwrite(str(manifest.parent / "mask.png"), mask)
    spec["queries"] = {"type": "grid", "stride": 4, "margin": 1, "mask": "mask.png"}
    manifest.write_text(json.dumps(spec))
    _, uv, ids, _, _ = load_inputs(manifest)
    np.testing.assert_array_equal(uv, [[9, 5]])
    np.testing.assert_array_equal(ids, [6])


@pytest.mark.parametrize("queries", [
    {"type": "explicit", "uv": [[16, 0]], "ids": [1]},
    {"type": "explicit", "uv": [[1, 1], [2, 2]], "ids": [1, 1]},
    {"type": "explicit", "uv": [[float("nan"), 0]], "ids": [1]},
    {"type": "explicit", "uv": [[1, 1]], "ids": [1, 2]},
])
def test_rejects_ambiguous_or_invalid_queries(manifest, queries):
    spec = json.loads(manifest.read_text())
    spec["queries"] = queries
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_inputs(manifest)


def test_fixed_windows_include_overlap_and_exact_endpoint():
    assert fixed_windows(88) == [
        {"start": 0, "end": 47, "length": 48}, {"start": 40, "end": 87, "length": 48}]
    assert fixed_windows(100)[-1] == {"start": 80, "end": 99, "length": 20}
    assert fixed_windows(1) == [{"start": 0, "end": 0, "length": 1}]
    with pytest.raises(ValueError):
        fixed_windows(100, chunk_size=8, overlap=8)


def test_cli_dry_run_exports_no_predictions_and_refuses_overwrite(manifest, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_baseline.py"
    output = tmp_path / "run"
    args = [sys.executable, str(script), "--manifest", str(manifest),
            "--output", str(output), "--dry-run"]
    subprocess.run(args, check=True, capture_output=True, text=True)
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "inputs_validated_no_inference"
    assert run["dry_run"] is True
    assert not (output / "tracks.npz").exists()
    assert subprocess.run(args, capture_output=True).returncode != 0


def test_failed_input_leaves_failed_run_record(manifest, tmp_path):
    spec = json.loads(manifest.read_text())
    spec["input"] = "missing.mp4"
    manifest.write_text(json.dumps(spec))
    script = Path(__file__).resolve().parents[1] / "scripts/run_baseline.py"
    output = tmp_path / "failed"
    result = subprocess.run([sys.executable, str(script), "--manifest", str(manifest),
                             "--output", str(output), "--dry-run"], capture_output=True)
    assert result.returncode != 0
    record = json.loads((output / "run.json").read_text())
    assert record["status"] == "failed"
    assert record["error_type"] == "FileNotFoundError"


def test_prepared_pixels_must_match_before_inference(manifest):
    *_,info=load_inputs(manifest)
    spec=json.loads(manifest.read_text())
    spec['input_bridge']={key:info[key] for key in ('processed_images_sha256','query_uv_sha256','query_ids_sha256')}
    manifest.write_text(json.dumps(spec))
    load_inputs(manifest)
    image=cv2.imread(str(manifest.parent/'frames/001.png'))
    image[0,0]=255
    assert cv2.imwrite(str(manifest.parent/'frames/001.png'),image)
    with pytest.raises(ValueError,match='prepared input identity changed: processed_images_sha256'):
        load_inputs(manifest)
