"""Constructed CPU protocol checks; no real tracking/evaluation data."""
import copy,importlib.util
from pathlib import Path
import pytest
from test_cost_objective import make_payload
SPEC=importlib.util.spec_from_file_location('parallel_grid',Path(__file__).resolve().parents[1]/'scripts/parallel_scheduler_grid.py');M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)

def grids():
    shards=[];configs=[]
    for i in range(4):
        p=make_payload({f'candidate_{i}_{j}':([9.,18.],[.3+j*.01,.3+j*.01]) for j in range(5)})
        p['hardware']['gpu_uuid']='SYNTHETIC-GPU-'+str(i)
        for r in p['records']:r['hardware']=copy.deepcopy(p['hardware'])
        for c in p['configs']:
            if c['config_id']!='fixed_48':
                c['policy_name']='learned_direct';configs.append(copy.deepcopy(c))
        shards.append(p)
    return shards,{'configs':configs}

def test_parallel_selection_uses_matched_baseline_and_complete_grid():
    shards,plan=grids()
    # Double one GPU's times for both candidates and its reference. Ratios stay equal.
    for r in shards[1]['records']:r['runtime_s']*=2
    frozen=M.aggregate(shards,plan)
    assert frozen['selections'][0]['chosen_config_id']=='candidate_0_0'
    assert all(abs(v['runtime_ratio_to_matched_fixed48']-.9)<1e-12 for v in frozen['config_summaries'].values())
    assert not frozen['test_data_used']
    with pytest.raises(ValueError,match='All20settings'):M.aggregate(shards[:3],plan)

def test_changed_device_class_or_candidate_gpu_or_test_rows_refused():
    for mutation in ('class','candidate_device','test'):
        shards,plan=grids()
        if mutation=='class':
            shards[1]['hardware']['gpu_name']='OTHER-CLASS'
            for r in shards[1]['records']:r['hardware']['gpu_name']='OTHER-CLASS'
        elif mutation=='candidate_device':shards[1]['records'][-1]['hardware']['gpu_uuid']='DIFFERENT'
        else:shards[0]['records'][0]['split']='test'
        with pytest.raises(ValueError):M.aggregate(shards,plan)

def test_partition_balances_by_saved_completion_count_only():
    _,plan=grids();counts={c['config_id']:3 for c in plan['configs'][:8]};counts['fixed_48']=3
    groups=M.partition(plan['configs'],counts)
    assert len(groups)==4 and len({x for g in groups for x in g})==20
    loads=[6*(len(g)+1)-(sum(counts.get(x,0) for x in g)+counts.get('fixed_48',0) if i==0 else 0) for i,g in enumerate(groups)]
    assert max(loads)<=36


def test_backup_timeout_recovery_does_not_repeat_completed_inference(tmp_path,monkeypatch):
    folder=tmp_path/'already-completed';folder.mkdir();run=folder/'run.json';run.write_text('{"status":"completed","measurement_eligible":true}');score=folder/'score.json';score.write_text('{"synthetic_fixture":true}');original=run.read_bytes()
    receipts=tmp_path/'receipts';receipts.mkdir();p=receipts/'job-000.json';note={'status':'started','job':{'run_dir':str(folder),'score_path':str(score)},'backup':{'archive':'synthetic-archive','sha256':'synthetic-sha'}};p.write_text(__import__('json').dumps(note))
    calls=[]
    def execute(*args):
        calls.append(True)
        if len(calls)==1:raise TimeoutError('synthetic delayed backup acknowledgement')
        assert __import__('json').loads(p.read_text())['status']=='completed_audited_backup'
    monkeypatch.setattr(M.driver,'execute',execute);monkeypatch.setattr(M,'verify_bundle',lambda *a:None);monkeypatch.setattr(M,'wait_for_backup',lambda *a:{'verified_sha256':'synthetic-sha'})
    status=tmp_path/'shard-0'/'status.json';status.parent.mkdir()
    M.execute_with_backup_recovery([],receipts,'unused','unused','unused',status)
    assert len(calls)==2 and run.read_bytes()==original
    assert __import__('json').loads(p.read_text())['backup_ack']['verified_sha256']=='synthetic-sha'
