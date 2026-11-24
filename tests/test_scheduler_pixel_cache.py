"""Synthetic cache identity test: never Point4D measurement evidence."""
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from adaptive_point4d.inputs import load_inputs
spec=importlib.util.spec_from_file_location('cache_pixels',Path(__file__).resolve().parents[1]/'scripts/cache_scheduler_pixels.py')
cache=importlib.util.module_from_spec(spec);spec.loader.exec_module(cache)


def test_lossless_cache_preserves_model_input_and_retains_original(tmp_path):
    source=tmp_path/'rgb';source.mkdir()
    rng=np.random.default_rng(123)
    for i in range(3):
        assert cv2.imwrite(str(source/f'rgb_{i:05d}.jpg'),rng.integers(0,256,(60,80,3),dtype=np.uint8))
    p=tmp_path/'runner.json'
    data={'schema_version':1,'sequence_id':'synthetic','input':'rgb','image_hw':[20,30],
          'max_frames':3,'queries':{'type':'explicit','uv':[[2,3]],'ids':[7]}}
    p.write_text(json.dumps(data));before=load_inputs(p)
    data['input_bridge']={'projection_status':'passed',**{k:before[-1][k] for k in ('processed_images_sha256','query_uv_sha256','query_ids_sha256')}}
    p.write_text(json.dumps(data));old_bytes=p.read_bytes()
    cached=cache.cache_pixels(p,tmp_path/'cache')
    after=load_inputs(cached)
    for a,b in zip(before[:4],after[:4]):np.testing.assert_array_equal(a,b)
    assert p.read_bytes()==old_bytes and len(list(source.glob('*.jpg')))==3
    provenance=json.loads(cached.read_text())['processed_pixel_cache']
    assert len(provenance['original_source_files'])==3
    cache.activate_cache(p,cached,release_source=True)
    assert not source.exists()
    assert (tmp_path/'original_runner_manifest.json').read_bytes()==old_bytes
    np.testing.assert_array_equal(load_inputs(p)[0],before[0])
    # The cache is not trusted merely because it was generated locally.
    cv2.imwrite(str(tmp_path/'cache/rgb_00000.png'),np.zeros((20,30,3),dtype=np.uint8))
    with pytest.raises(ValueError,match='prepared input identity changed'):load_inputs(cached)


def test_activation_refuses_changed_original_manifest(tmp_path):
    # Synthetic malformed activation must stop before writing/deleting anything.
    from adaptive_point4d.collection_backup import digest
    original=tmp_path/'runner.json';original.write_text('{}')
    candidate=tmp_path/'candidate.json'
    candidate.write_text(json.dumps({'processed_pixel_cache':{'original_runner_manifest_sha256':'0'*64}}))
    with pytest.raises(ValueError,match='original manifest changed'):
        cache.activate_cache(original,candidate,release_source=True)
    assert original.read_text()=='{}'
    assert not (tmp_path/'original_runner_manifest.json').exists()
