"""Audit the requested validation screen from real exported artifacts.

The frozen input bridge supplies the expected RGB digest. Host preparation
verifies the actual RGB once; this auditor checks every run's loaded-input
digest against that bridge without decoding the video again for each setting.
"""
import json
import math
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import ChunkResult, GroundTruth, SequenceManifest
from adaptive_point4d.cost_objective import RUNTIME_SCOPE
from adaptive_point4d.inputs import array_sha256
from adaptive_point4d.measurement_provenance import (
    build_effective_config, canonical_sha256, file_sha256, input_signature,
    load_measurement_protocol, verify_source_snapshot,
)
from adaptive_point4d.memory_sampling import weighted_memory
from adaptive_point4d.metrics import score_chunk_result
from adaptive_point4d.policies import validate_sixway_config
from adaptive_point4d.validation_artifacts import _audit_journal, _hardware, _same_array

PINNED_CHECKPOINT_SHA256='dacdabdd8678da9f247f6ac51aefcd1771a94af4b677166a5683b6971c4950cb'
PINNED_UPSTREAM_COMMIT='4da8153711a4d37afbdea9cdc789db20ac9d3f4a'


def read(path):
    def nonfinite(value):raise ValueError('Nonfinite JSON value: '+value)
    return json.loads(Path(path).read_text(),parse_constant=nonfinite)


def require(condition,message):
    if not condition:raise ValueError(message)


def argument(argv,flag):
    require(argv.count(flag)==1,'Ambiguous or missing frozen command argument: '+flag)
    return argv[argv.index(flag)+1]


def declared_input(root,declaration_path,declaration,sequence_id,cache):
    key=('video',sequence_id)
    if key in cache:return cache[key]
    rows=[video for video in declaration['videos'] if video['sequence_id']==sequence_id]
    require(len(rows)==1,'Sequence is not uniquely declared')
    video=rows[0];base=declaration_path.parent/'inputs'/sequence_id
    artifacts={}
    for name,note in video['artifacts'].items():
        path=base/name
        require(file_sha256(path)==note['sha256'],'Frozen input bytes differ: '+name)
        artifacts[name]=read(path)
    manifest=SequenceManifest.from_dict(artifacts['sequence_manifest.json'])
    truth=GroundTruth.from_dict(artifacts['ground_truth.json'])
    runner=artifacts['runner_manifest.json'];bridge=runner['input_bridge']
    frames=np.asarray(manifest.frame_ids,dtype=np.int64)
    uv=np.asarray(runner['queries']['uv'],dtype=np.float32)
    ids=np.asarray(runner['queries']['ids'])
    require(manifest.split=='val' and manifest.sequence_id==sequence_id
            and manifest.manifest_version=='0.3','Frozen screen requires a v0.3 validation sequence')
    require(len(frames)==video['frame_count'] and len(ids)==video['query_count'],
            'Frozen sequence/query counts differ')
    require(truth.sequence_id==sequence_id and truth.coordinate_frame==manifest.coordinate_frame
            and truth.frame_ids==manifest.frame_ids and truth.query_ids==ids.tolist()
            and [q.query_id for q in manifest.queries]==ids.tolist(),
            'Frozen ground-truth frame/query identities differ')
    require(bridge['source_frame_ids']==frames.tolist() and bridge['query_ids']==ids.tolist(),
            'Frozen input bridge frame/query identities differ')
    require(bridge['sequence_manifest_sha256']==video['artifacts']['sequence_manifest.json']['sha256']
            and bridge['ground_truth_sha256']==video['artifacts']['ground_truth.json']['sha256'],
            'Input bridge references different annotation/sequence bytes')
    require(bridge['query_uv_sha256']==array_sha256(uv) and bridge['query_ids_sha256']==array_sha256(ids),
            'Frozen query pixels/IDs differ from bridge hashes')
    require(np.allclose(uv,np.asarray([q.pixel_xy for q in manifest.queries]),rtol=0,atol=2e-5),
            'Frozen query pixels differ from sequence contract')
    hashes={name:bridge[name] for name in ('processed_images_sha256','query_uv_sha256','query_ids_sha256')}
    data={'manifest':manifest,'truth':truth,'runner':runner,'bridge':bridge,
          'frames':frames,'uv':uv,'ids':ids,'hashes':hashes,'video':video,
          'input_signature':input_signature(hashes,frames,ids,uv,runner['image_hw'])}
    cache[key]=data
    return data


def audit_requested_job(root,declaration_path,declaration,job,folder,run,score,cache=None):
    """Return a hash receipt only after identity, raw tracks and costs agree."""
    root=Path(root).resolve();declaration_path=Path(declaration_path).resolve();folder=Path(folder)
    cache={} if cache is None else cache
    config_id=job['config_id'];sequence_id=job['sequence_id'];policy=job['policy'];repeat=job['repeat_id']
    require(run.get('status')=='completed' and run.get('measurement_eligible') is True
            and run.get('dry_run') is False,'Run is not an actual measured completion')
    require(run.get('config_id')==config_id and run.get('sequence_id')==sequence_id
            and run.get('repeat_id')==repeat and run.get('policy')==policy and run.get('split')=='val',
            'Run config/sequence/repetition/policy identity differs from declaration')
    configs=[c for c in declaration['configs'] if c['config_id']==config_id]
    require(len(configs)==1 and configs[0]['policy']==policy,'Configuration is not uniquely declared')
    protocol=load_measurement_protocol(declaration['measurement_protocol'])
    protocol_path=root/argument(job['run_argv'],'--measurement-protocol')
    require(file_sha256(protocol_path)==declaration['measurement_protocol_sha256']
            and read(protocol_path)==protocol,'Frozen measurement protocol file differs')
    require(protocol['kind']=='policy_single_pass_screen_v2' and repeat==0
            and run.get('measurement_protocol')==protocol
            and run.get('measurement_protocol_sha256')==canonical_sha256(protocol)
            and run.get('seed')==protocol['repeat_seeds'][repeat]
            and run.get('warmup_runs')==0 and run.get('warmup_records')==[]
            and not list(folder.glob('warmup-*')),'Run is not the declared one-pass/no-warmup screen')
    expected_path=declaration_path.parent/'effective_configs'/(config_id+'.json')
    effective=read(expected_path);actual_path=folder/'effective_config.json'
    policy_path=declaration_path.parent/'policies'/(config_id+'.json');config=read(policy_path)
    rebuilt=build_effective_config(config_id,policy,config,protocol,'0.3')
    require(effective==rebuilt==read(actual_path)==run.get('effective_config')
            and actual_path.read_bytes()==expected_path.read_bytes()
            and run.get('config_sha256')==canonical_sha256(effective)
            and run.get('effective_config_file_sha256')==file_sha256(actual_path),
            'Actual effective config differs from declared bytes/config hash')
    require(run.get('policy_config')==config and run.get('policy_contract')==effective['policy_contract']
            and run.get('tracker_settings')==effective['tracker_settings']
            and run.get('threshold_override')==effective['threshold_override']
            and run.get('allow_untuned')==effective['allow_untuned'],
            'Actual policy/tracker settings differ from frozen configuration')
    validation_config=dict(config)
    if config.get('scheduler_path'):
        validation_config['scheduler_path']=str((root/config['scheduler_path']).resolve())
    validate_sixway_config(policy,validation_config)
    if policy=='learned_direct':
        declared=configs[0]
        require(config.get('model_name')==declared['model'] and config.get('cost')==declared['cost']
                and config.get('penalty')==declared['lambda']
                and file_sha256(root/config['scheduler_path'])==declaration['models_sha256'],
                'Learned model/cost/lambda/checkpoint differs from declared sweep')
    require(run.get('fresh_tracker_session') is True and run.get('rng_reset_before_execution') is True
            and run.get('measurement_phase')=='measurement' and run.get('runtime_scope')==RUNTIME_SCOPE
            and run.get('execution_backend')=={'kind':'point4d_cuda','measured_backend':True,
                'class':'adaptive_point4d.handoff.Point4DBackend'},'Unverified execution backend/session/runtime scope')
    source=run['source_provenance'];source_key=('source',canonical_sha256(source))
    require(source.get('clean') is True and run.get('runner_dirty') is False
            and run.get('runner_commit')==source.get('source_revision'),'Actual source revision is dirty or inconsistent')
    if source_key not in cache:
        verify_source_snapshot(source,root=root);cache[source_key]=True
    hardware=_hardware(run['hardware'])
    lock=read(root/'configs/upstream.json')
    require(run.get('upstream_lock')==lock and lock['commit']==PINNED_UPSTREAM_COMMIT
            and run['hardware'].get('upstream_commit')==PINNED_UPSTREAM_COMMIT
            and run['hardware'].get('checkpoint_sha256')==PINNED_CHECKPOINT_SHA256,
            'Checkpoint/upstream differs from pinned backbone')
    data=declared_input(root,declaration_path,declaration,sequence_id,cache)
    manifest=data['manifest'];truth=data['truth'];frames=data['frames'];ids=data['ids'];uv=data['uv']
    require(run.get('sequence_manifest')==manifest.to_dict()
            and run.get('sequence_manifest_sha256')==data['video']['artifacts']['sequence_manifest.json']['sha256']
            and run.get('frame_count')==len(frames) and run.get('query_count')==len(ids),
            'Actual sequence manifest/frame/query counts differ')
    require(run.get('input_signature')==data['input_signature']
            and run.get('input',{}).get('spec')==data['runner']
            and all(run.get('input',{}).get(name)==value for name,value in data['hashes'].items()),
            'Actual loaded RGB/query hashes differ from frozen input bridge')
    result_path=folder/'chunk_result.json';tracks_path=folder/'tracks.npz'
    result=ChunkResult.from_dict(read(result_path));result.costs.require_measured()
    require(result.sequence_id==sequence_id and result.config_id==policy
            and result.frame_ids==frames.tolist() and result.query_ids==ids.tolist()
            and result.coordinate_frame==manifest.coordinate_frame and result.result_version=='0.3'
            and result.overlap==manifest.overlap,'Result is not the complete declared video/query cohort')
    with np.load(tracks_path,allow_pickle=False) as tracks:
        for name,value in [('traj',result.trajectories_global),('conf',result.confidence),('query_uv',uv),
                           ('query_ids',ids),('frame_ids',frames),('model_frame_ids',np.arange(len(frames)))]:
            _same_array(tracks[name],value,name)
    cost=run['costs']
    require(result.costs.runtime_s==cost['runtime_s'] and result.costs.n_passes==cost['n_passes']
            and result.costs.peak_memory_mb*2**20==cost['peak_cuda_allocated_bytes'],
            'Scored result and execution costs differ')
    journal=_audit_journal(folder,run['passes'],run['decisions'],cost,uv,ids,frames,identity=run,result=result)
    signal=result.optional_signals['policy_execution']
    require(signal['seed']==run['seed'] and signal['policy_version']==effective['policy_contract']['policy_version']
            and signal['candidate_lengths']==effective['policy_contract']['candidate_lengths']
            and signal['runtime_scope']==RUNTIME_SCOPE and signal['verification_only'] is False,
            'Result seed/version/menu/runtime differs from declared run')
    summary=score_chunk_result(result,truth)
    expected_score={'sequence_id':sequence_id,'config_id':policy,'split':'val',
                    'example_origin':manifest.example_origin,'measured_costs':True,'score':summary.to_dict()}
    require(score==expected_score,'Saved score differs from recomputed tracks/ground truth')
    require(summary.n_missing_pred==0 and summary.epe is not None,'Incomplete scored prediction coverage')
    memory_path=folder/'memory_samples.json';memory=read(memory_path)
    bounds=(cost['execution_window_start_s'],cost['execution_window_end_s'])
    computed=weighted_memory(memory['samples'],bounds)
    require(memory['summary']==run['memory_sampling']
            and all(memory['summary'].get(key)==value for key,value in computed.items())
            and math.isclose(computed['duration_seconds'],cost['runtime_s'],rel_tol=1e-9,abs_tol=1e-7),
            'Saved average memory differs from measured-window time integration')
    return {'job_id':job['job_id'],'status':'audited','score_recomputed':True,
        'input_verification':'run loaded-input hashes match frozen bridge; RGB verification is a host setup gate',
        'run_sha256':file_sha256(folder/'run.json'),'result_sha256':file_sha256(result_path),
        'tracks_sha256':file_sha256(tracks_path),'score_sha256':file_sha256(folder/'score.json'),
        'memory_samples_sha256':file_sha256(memory_path),'effective_config_sha256':file_sha256(actual_path),
        'frozen_input_sha256':{name:note['sha256'] for name,note in data['video']['artifacts'].items()},
        'measurement_protocol_sha256':canonical_sha256(protocol),
        'source_revision':source['source_revision'],'hardware':hardware,'journal':journal}
