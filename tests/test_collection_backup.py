"""Synthetic CPU backup checks; no Point4D result or GPU improvement claims."""
import json
from pathlib import Path
import pytest
from adaptive_point4d.collection_backup import publish_bundle,verify_bundle,wait_for_backup,digest


def job_fixture(tmp_path):
    folder=tmp_path/'boundary';folder.mkdir();(folder/'run.json').write_text('{"synthetic":true}')
    job={'output':str(folder),'prefix_chunks':2,'input_hashes':{}}
    for key in ('input_manifest','sequence_manifest','ground_truth'):
        path=tmp_path/(key+'.json');path.write_text('{"synthetic":true}')
        job[key]=str(path);job['input_hashes'][key]=digest(path)
    return folder,job


def test_complete_bundle_and_ack_are_required(tmp_path):
    folder,job=job_fixture(tmp_path);spool=tmp_path/'spool'
    receipt=publish_bundle(folder,job,spool)
    manifest=verify_bundle(receipt['archive'],receipt['sha256'])
    assert set(manifest['files'])=={'boundary/run.json','inputs/input_manifest.json','inputs/sequence_manifest.json','inputs/ground_truth.json'}
    with pytest.raises(TimeoutError):wait_for_backup(receipt,spool,timeout=0)
    (spool/'acks').mkdir();ack=spool/'acks'/(receipt['job_id']+'.json')
    ack.write_text(json.dumps({'job_id':receipt['job_id'],'verified_sha256':'wrong','bytes':receipt['bytes'],'storage':'local_verified'}))
    with pytest.raises(ValueError,match='invalid off-host'):wait_for_backup(receipt,spool,timeout=1)
    value={'job_id':receipt['job_id'],'verified_sha256':receipt['sha256'],'bytes':receipt['bytes'],'storage':'local_verified'}
    ack.write_text(json.dumps(value));assert wait_for_backup(receipt,spool,timeout=1)==value
    with Path(receipt['archive']).open('ab') as f:f.write(b'corrupted')
    with pytest.raises(ValueError,match='archive checksum'):verify_bundle(receipt['archive'],receipt['sha256'])


def test_no_credentials_symlinks_or_changed_inputs(tmp_path):
    folder,job=job_fixture(tmp_path)
    (folder/'private.key').write_text('synthetic secret')
    with pytest.raises(ValueError,match='unexpected boundary'):publish_bundle(folder,job,tmp_path/'spool')
    (folder/'private.key').unlink();(folder/'alias.json').symlink_to(tmp_path/'ground_truth.json')
    with pytest.raises(ValueError,match='symlinks'):publish_bundle(folder,job,tmp_path/'spool')
    (folder/'alias.json').unlink();Path(job['input_manifest']).write_text('{}')
    with pytest.raises(ValueError,match='frozen backup input'):publish_bundle(folder,job,tmp_path/'spool')


def test_verified_restore_survives_loss_of_original(tmp_path):
    from adaptive_point4d.collection_backup import restore_bundle
    import shutil
    folder,job=job_fixture(tmp_path)
    receipt=publish_bundle(folder,job,tmp_path/'spool')
    shutil.rmtree(folder)
    destination=tmp_path/'recovered'
    manifest=restore_bundle(receipt['archive'],receipt['sha256'],destination)
    assert json.loads((destination/'boundary/run.json').read_text())=={'synthetic':True}
    assert manifest['job']==job
    assert not folder.exists()
    with pytest.raises(FileExistsError):
        restore_bundle(receipt['archive'],receipt['sha256'],destination)
    with pytest.raises(ValueError,match='checksum'):
        restore_bundle(receipt['archive'],'0'*64,tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()
