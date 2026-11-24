"""Synthetic cache release guard; no real training labels."""
import importlib.util
import json
from pathlib import Path
import pytest
from adaptive_point4d.collection_backup import digest
spec=importlib.util.spec_from_file_location('release_cache',Path(__file__).resolve().parents[1]/'scripts/release_scheduler_annotation_cache.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_changed_contract_prevents_source_deletion(tmp_path):
    folder=tmp_path/'selected/train/synthetic';folder.mkdir(parents=True)
    annotation=folder/'anno.npz';annotation.write_bytes(b'synthetic source')
    truth=tmp_path/'truth.json';truth.write_text('{}')
    sequence=tmp_path/'sequence.json';sequence.write_text('{}')
    runner=tmp_path/'runner.json';runner.write_text(json.dumps({'input_bridge':{
        'projection_status':'passed','ground_truth_sha256':digest(truth),
        'sequence_manifest_sha256':digest(sequence),'annotation_sha256':digest(annotation)}}))
    scene={'sequence_id':'synthetic','path':str(folder),'input_manifest':str(runner),
        'ground_truth':str(truth),'sequence_manifest':str(sequence),'annotation_sha256':digest(annotation)}
    (tmp_path/'train-progress.json').write_text(json.dumps({'status':'pulling','dataset':'synthetic','revision':'fixture','selected':[scene]}))
    truth.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='retained contract changed'):module.release(tmp_path)
    assert annotation.exists()
    truth.write_text('{}');module.release(tmp_path)
    assert not annotation.exists() and truth.exists() and runner.exists()
    ledger=json.loads((tmp_path/'annotation-cache-release-ledger.json').read_text())
    assert ledger[0]['revision']=='fixture' and ledger[0]['sha256']==scene['annotation_sha256']


def test_test_cache_release_requires_explicit_split_and_preserves_prepared_data(tmp_path):
    folder=tmp_path/'selected/test/reserved';folder.mkdir(parents=True)
    annotation=folder/'anno.npz';annotation.write_bytes(b'synthetic test annotation')
    truth=tmp_path/'truth.json';truth.write_text('{}')
    sequence=tmp_path/'sequence.json';sequence.write_text('{}')
    runner=tmp_path/'runner.json';runner.write_text(json.dumps({'input_bridge':{
        'projection_status':'passed','ground_truth_sha256':digest(truth),
        'sequence_manifest_sha256':digest(sequence),'annotation_sha256':digest(annotation)}}))
    scene={'sequence_id':'reserved','path':str(folder),'input_manifest':str(runner),
        'ground_truth':str(truth),'sequence_manifest':str(sequence),'annotation_sha256':digest(annotation)}
    (tmp_path/'test-progress.json').write_text(json.dumps({'status':'pulling','dataset':'synthetic','revision':'fixture','selected':[scene]}))
    module.release(tmp_path)
    assert annotation.exists()
    module.release(tmp_path,splits=('test',))
    assert not annotation.exists() and truth.exists() and runner.exists()
    assert json.loads((tmp_path/'annotation-cache-release-ledger.json').read_text())[0]['split']=='test'
