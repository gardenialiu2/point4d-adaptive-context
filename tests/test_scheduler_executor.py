"""CPU-only executor guards: never launch a GPU on changed or partial inputs."""
import importlib.util
import json
from pathlib import Path
import pytest
from test_scheduler_labels import fixture
from adaptive_point4d.scheduler_labels import sha
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('executor',ROOT/'scripts/run_scheduler_collection.py')
executor=importlib.util.module_from_spec(spec);spec.loader.exec_module(executor)

def test_frozen_hash_refusal_precedes_gpu_launch(tmp_path, monkeypatch):
    jobs=[]
    for split in ('train','val'):
        _,job=fixture(tmp_path/split,split=split,family='fixture-'+split)
        input_path=tmp_path/(split+'.json');input_path.write_text('{}')
        job['input_manifest']=str(input_path)
        job['input_hashes']={key:sha(job[key]) for key in ('input_manifest','sequence_manifest','ground_truth')}
        jobs.append(job)
    plan={'families':{'train':['fixture-train'],'val':['fixture-val']},'jobs':jobs}
    Path(jobs[0]['input_manifest']).write_text('{"changed":true}')
    monkeypatch.setattr(executor.subprocess,'run',lambda *a,**kw:pytest.fail('GPU launch forbidden'))
    with pytest.raises(ValueError,match='frozen input changed'):
        executor.execute(plan,['0','1','2','3'],tmp_path/'receipts','no-upstream','no-checkpoint',True)


def test_resume_requires_backup_before_skipping_existing(tmp_path, monkeypatch):
    jobs=[]
    for split in ('train','val'):
        _,job=fixture(tmp_path/split,split=split,family='fixture-'+split)
        input_path=tmp_path/(split+'.json');input_path.write_text('{}')
        job['input_manifest']=str(input_path)
        job['input_hashes']={key:sha(job[key]) for key in ('input_manifest','sequence_manifest','ground_truth')}
        run_path=Path(job['output'])/'run.json'
        run=json.loads(run_path.read_text());run['input']={'spec':{}}
        run_path.write_text(json.dumps(run))
        jobs.append(job)
    plan={'families':{'train':['fixture-train'],'val':['fixture-val']},'jobs':jobs}
    monkeypatch.setattr(executor,'export_boundary',lambda *a,**kw:[])
    monkeypatch.setattr(executor.subprocess,'run',lambda *a,**kw:pytest.fail('GPU launch forbidden'))
    with pytest.raises(ValueError,match='resuming requires a verified off-host backup'):
        executor.execute(plan,['0'],tmp_path/'receipts','unused','unused',True)
