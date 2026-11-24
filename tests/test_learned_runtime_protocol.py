"""Synthetic CPU regression checks, never measured tracking results."""
from dataclasses import replace
from unittest.mock import patch
import json
import numpy as np
from adaptive_point4d.contracts import PolicyDecision
from adaptive_point4d.runner import run_policy_session
from adaptive_point4d.measurement_provenance import build_effective_config
from test_policy_execution import FakeSession,manifest


def test_runtime_history_excludes_current_confidence_chunk():
    spec=replace(manifest(240),manifest_version='0.3',lengths=[32,48,64,80,96,128])
    observed=[]
    def decision(name,**kw):
        observed.append((kw['result'].frame_ids[-1],[dict(c) for c in kw['previous_chunks']]))
        return PolicyDecision('0.3','learned_direct','direct',48,'confidence-v1',kw['sequence_id'],kw['state_id'],'previous_accepted',None)
    with patch('adaptive_point4d.runner.decide',side_effect=decision):
        run_policy_session(FakeSession(240),spec,np.arange(240),'learned_direct')
    assert [len(h) for _,h in observed[:4]]==[0,1,2,2]
    assert all(c['chosen_length']==48 for _,history in observed for c in history)


def test_six_length_measurement_fingerprints_weights(tmp_path):
    p=tmp_path/'scheduler.json';p.write_text('{}')
    config={'scheduler_path':str(p),'model_name':'history_tree'}
    protocol={'schema_version':1,'kind':'policy_measurement_protocol_v1','repeat_seeds':[0,0,0],'warmup_runs':1}
    a=build_effective_config('setting','learned_direct',config,protocol,'0.3')
    assert a['policy_contract']['candidate_lengths']==[32,48,64,80,96,128]
    p.write_text('{"changed":true}')
    b=build_effective_config('setting','learned_direct',config,protocol,'0.3')
    assert a['scheduler_file_sha256']!=b['scheduler_file_sha256']


def test_grid_freeze_uses_runtime_and_error_and_never_memory_or_test():
    import importlib.util
    from pathlib import Path
    from test_cost_objective import make_payload
    path=Path(__file__).resolve().parents[1]/'scripts/run_scheduler_validation_grid.py'
    spec=importlib.util.spec_from_file_location('grid_execution',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    payload=make_payload({'fast_bad':([9.,18.],[.8,.8]),'slow_good':([12.,24.],[.1,.1])})
    for c in payload['configs']:
        if c['config_id']!='fixed_48':c['policy_name']='learned_direct'
    frozen=module.freeze_grid(payload)
    assert frozen['selections'][0]['chosen_config_id']=='fast_bad' # baseline is a reference, not a learned setting
    assert frozen['selections'][1]['chosen_config_id']=='slow_good'
    assert not frozen['test_data_used']
    payload['records'][0]['split']='test'
    import pytest
    with pytest.raises(ValueError,match='Only validation'):module.freeze_grid(payload)


def test_no_eligible_grid_setting_never_relaxes_budget():
    import importlib.util
    from pathlib import Path
    from test_cost_objective import make_payload
    path=Path(__file__).resolve().parents[1]/'scripts/run_scheduler_validation_grid.py'
    spec=importlib.util.spec_from_file_location('empty_grid',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    payload=make_payload({'too_slow':([20.,40.],[.1,.1])})
    for c in payload['configs']:
        if c['config_id']!='fixed_48':c['policy_name']='learned_direct'
    frozen=module.freeze_grid(payload)
    assert frozen['selections'][0]['chosen_config_id'] is None
    assert frozen['selections'][0]['status']=='no_eligible_learned_setting'


def test_actual_cpu_producer_learned_artifacts_replay_and_reject_changed_weights(tmp_path):
    import pytest
    from pathlib import Path
    from test_validation_artifacts import fixture,produce,source_stamp
    from adaptive_point4d.scheduler import LinearErrorModel
    from adaptive_point4d.validation_artifacts import _audit_journal
    from adaptive_point4d.contracts import ChunkResult
    from adaptive_point4d.measurement_provenance import file_sha256
    _,_,sources=fixture(tmp_path,candidates=('fixed_48',),long_clip=True)
    val=sources[1];sequence=val['imported']/'sequence_manifest.json'
    d=json.loads(sequence.read_text());d.update(manifest_version='0.3',lengths=[32,48,64,80,96,128]);sequence.write_text(json.dumps(d))
    model=LinearErrorModel().fit(np.array([[0.,0.,0.],[1.,1.,1.]]),np.tile([2.,.1,2.,2.,2.,2.],(2,1)))
    saved={'scheduler_version':'0.3','evidence_gate':'passed','selected_model':'linear','lambda_m_per_gib':0.,'models':{'linear':model.to_dict()}}
    weights=tmp_path/'synthetic-scheduler.json';weights.write_text(json.dumps(saved));config=tmp_path/'policy.json';config.write_text(json.dumps({'scheduler_path':str(weights),'model_name':'linear'}))
    folder=tmp_path/'learned-measurement'
    produce(folder,val['output']/'runner_manifest.json',sequence,tmp_path/'protocol.json','learned_direct',0,'synthetic-linear',source_stamp(),config_path=config)
    run=json.loads((folder/'run.json').read_text());result=ChunkResult.from_dict(json.loads((folder/'chunk_result.json').read_text()))
    with np.load(folder/'tracks.npz') as a:uv,ids,frames=a['query_uv'],a['query_ids'],a['frame_ids']
    args=(folder,run['passes'],run['decisions'],run['costs'],uv,ids,frames)
    _audit_journal(*args,identity=run,result=result)
    assert run['effective_config']['scheduler_file_sha256']==file_sha256(weights)
    weights.write_text('{}')
    with pytest.raises(ValueError,match='weights changed'):_audit_journal(*args,identity=run,result=result)


def test_execution_waits_for_offhost_backup_before_starting_next_job(tmp_path,monkeypatch):
    import importlib.util,pytest
    from pathlib import Path
    from adaptive_point4d.collection_backup import digest
    spec=importlib.util.spec_from_file_location('backup_gated_grid',Path(__file__).resolve().parents[1]/'scripts/run_scheduler_validation_grid.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    source=tmp_path/'source.json';source.write_text('{}');folder=tmp_path/'run'
    job={'run_dir':str(folder),'score_path':str(folder/'score.json'),'input_manifest':str(source),'sequence_manifest':str(source),'ground_truth':str(source),'input_hashes':{k:digest(source) for k in ['input_manifest','sequence_manifest','ground_truth']},'run_argv':['fake-run'],'score_argv':['fake-score'],'config_id':'synthetic','sequence_id':'synthetic','repeat_id':0}
    calls=[]
    def command(argv,**kwargs):
        calls.append(argv);folder.mkdir(exist_ok=True);(folder/'run.json').write_text(json.dumps({'status':'completed','measurement_eligible':True,'runner_dirty':False}));(folder/'score.json').write_text('{}')
    monkeypatch.setattr(m.subprocess,'run',command)
    monkeypatch.setattr(m,'publish_bundle',lambda *a,**kw:{'job_id':'synthetic-check'})
    def no_ack(*a,**kw):raise TimeoutError('synthetic missing offhost acknowledgement')
    monkeypatch.setattr(m,'wait_for_backup',no_ack)
    with pytest.raises(TimeoutError):m.execute([job,dict(job,run_dir=str(tmp_path/'second'))],tmp_path/'receipts',tmp_path/'spool','unused','unused',1)
    assert len(calls)==2
    assert not (tmp_path/'second').exists()
    assert json.loads((tmp_path/'receipts/job-000.json').read_text())['backup']['job_id']=='synthetic-check'
