"""Real files, importer, policy producer, raw journal and score; CPU CUDA/Git doubles."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from adaptive_point4d import requested_validation_audit as audit
from adaptive_point4d.contracts import SIX_WAY_LENGTHS
from adaptive_point4d.measurement_provenance import build_effective_config, file_sha256
from adaptive_point4d.policies import load_policy_config
from test_policy_batch import study_fixture
from test_validation_artifacts import produce, source_stamp

ROOT=Path(__file__).resolve().parents[1]


def write(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2)+'\n')


@pytest.fixture
def audited_job(tmp_path):
    study_fixture(tmp_path,lengths=SIX_WAY_LENGTHS,frame_count=120)
    prepared=tmp_path/'prepared';base=prepared/'inputs/val-sequence';base.mkdir(parents=True)
    for name in ('sequence_manifest.json','ground_truth.json'):
        (base/name).write_bytes((tmp_path/'val/imported'/name).read_bytes())
    runner=json.loads((tmp_path/'val/bridged/runner_manifest.json').read_text())
    runner['input']=str(tmp_path/'val/rgbs')
    write(base/'runner_manifest.json',runner)
    protocol=json.loads((ROOT/'configs/policy_single_pass_screen.json').read_text())
    protocol_path=tmp_path/'configs/protocol.json';write(protocol_path,protocol)
    (tmp_path/'configs/upstream.json').write_bytes((ROOT/'configs/upstream.json').read_bytes())
    config={**load_policy_config(),'validation_candidate':True}
    policy_path=prepared/'policies/reference.json';write(policy_path,config)
    effective=build_effective_config('reference','fixed_48',config,protocol,'0.3')
    write(prepared/'effective_configs/reference.json',effective)
    job={'job_id':'val-sequence/reference/repeat-0','sequence_id':'val-sequence',
         'config_id':'reference','repeat_id':0,'policy':'fixed_48','output':'outputs/reference',
         'run_argv':['python3','scripts/run_policy.py','--measurement-protocol','configs/protocol.json']}
    declaration={'configs':[{'config_id':'reference','policy':'fixed_48'}],
        'measurement_protocol':protocol,'measurement_protocol_sha256':file_sha256(protocol_path),
        'videos':[{'sequence_id':'val-sequence','frame_count':120,'query_count':2,
            'artifacts':{p.name:{'sha256':file_sha256(p)} for p in base.iterdir()}}], 'jobs':[job]}
    declaration_path=prepared/'declaration.json';write(declaration_path,declaration)
    folder=tmp_path/job['output']
    produce(folder,base/'runner_manifest.json',base/'sequence_manifest.json',protocol_path,
            'fixed_48',0,'reference',source_stamp(),config_path=policy_path)
    run=json.loads((folder/'run.json').read_text())
    # The CUDA boundary double advertises a synthetic hash; the audit fixture
    # explicitly substitutes the production pin, while retaining no GPU claim.
    run['hardware']['checkpoint_sha256']=audit.PINNED_CHECKPOINT_SHA256
    write(folder/'run.json',run)
    score=json.loads((folder/'score.json').read_text())
    return tmp_path,declaration_path,declaration,job,folder,run,score


def check(parts):
    with patch.object(audit,'verify_source_snapshot') as source:
        receipt=audit.audit_requested_job(*parts)
        source.assert_called_once()
    return receipt


def test_real_artifact_audit_recomputes_score_memory_and_raw_journal(audited_job):
    receipt=check(audited_job)
    assert receipt['status']=='audited' and receipt['score_recomputed']
    assert receipt['journal']['events_sha256']
    assert receipt['memory_samples_sha256']
    assert receipt['frozen_input_sha256']['ground_truth.json']


@pytest.mark.parametrize('mutation,match',[
    ('identity','identity differs'),('score','Saved score differs'),
    ('input_hash','RGB/query hashes differ'),('checkpoint','pinned backbone'),
    ('ground_truth','Frozen input bytes differ'),('memory','average memory differs'),
])
def test_inconsistent_artifacts_are_rejected(audited_job,mutation,match):
    root,path,declaration,job,folder,run,score=audited_job
    run=copy.deepcopy(run);score=copy.deepcopy(score)
    if mutation=='identity':run['config_id']='another-config'
    elif mutation=='score':score['score']['epe']+=1
    elif mutation=='input_hash':run['input']['processed_images_sha256']='0'*64
    elif mutation=='checkpoint':run['hardware']['checkpoint_sha256']='0'*64
    elif mutation=='ground_truth':
        truth=path.parent/'inputs/val-sequence/ground_truth.json'
        truth.write_bytes(truth.read_bytes()+b'\n')
    elif mutation=='memory':
        memory_path=folder/'memory_samples.json';memory=json.loads(memory_path.read_text())
        memory['samples'][0]['allocated_bytes']+=2**20;write(memory_path,memory)
    with pytest.raises(ValueError,match=match):
        check((root,path,declaration,job,folder,run,score))
