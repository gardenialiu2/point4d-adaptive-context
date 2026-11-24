"""Constructed CPU fixtures, never actual Point4D measurements."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_handoff import SceneBackend, session
from test_triple_runner import manifest as make_manifest
from adaptive_point4d.contracts import GroundTruth
from adaptive_point4d.triple_runner import collect_triple, save_triple_pass, save_incoming_state, write_triple_outputs
from adaptive_point4d.scheduler_labels import export_boundary, export_labels, validate_declaration
from adaptive_point4d.scheduler import train_payload, feature_matrix, SchedulerError


def write(path, value):
    path.write_text(json.dumps(value))


class SyntheticBackend(SceneBackend):
    def memory(self):
        return {'peak_cuda_allocated_bytes': 123456, 'peak_cuda_reserved_bytes': 234567}


def fixture(root, prefix=3, split='train', family='synthetic-train', lengths=(32,48,64)):
    root.mkdir()
    count = max(240, 40*prefix+max(lengths)+32)
    spec = replace(make_manifest(count), split=split, scene_family_id=family, sequence_id=family,
                   manifest_version="0.3" if len(lengths)==6 else "0.2", lengths=list(lengths))
    events = []
    def save(stage, index, chunk, snapshot):
        save_triple_pass(root, stage, index, chunk, spec.frame_ids)
        if stage == 'shared_prefix' and index == prefix - 1:
            save_incoming_state(root, snapshot)
    collection = collect_triple(session(count, SyntheticBackend()), spec, spec.frame_ids,
                                prefix_chunks=prefix, scoring_frame_ids=spec.frame_ids[40*prefix+max(lengths):],
                                on_pass=save, on_event=events.append)
    write_triple_outputs(root, collection, spec.frame_ids)
    (root / 'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    write(root / 'run.json', {'status': 'completed', 'dry_run': False, 'prefix_chunks': prefix,
                             'sequence_manifest': spec.to_dict(), 'source_frame_ids': spec.frame_ids,
                             'incoming_state_id': collection.prefix.state_id,
                             'scoring_frame_ids': collection.triple.scoring_frame_ids})
    write(root / 'manifest.json', spec.to_dict())
    gt = GroundTruth('0.1', spec.sequence_id, spec.coordinate_frame, spec.frame_ids,
                     [q.query_id for q in spec.queries], collection.final_snapshots[48].traj,
                     np.ones((count, 2), dtype=bool), np.ones((count, 2), dtype=bool))
    write(root / 'gt.json', gt.to_dict())
    return spec, {'sequence_manifest': str(root/'manifest.json'), 'ground_truth': str(root/'gt.json'),
                  'input_manifest': 'synthetic-not-for-gpu.json', 'output': str(root), 'prefix_chunks': prefix}


def test_history_schema_and_actual_trainer(tmp_path):
    spec, job = fixture(tmp_path/'train')
    rows = export_boundary(job['output'], spec, job['ground_truth'], 3, synthetic=True)
    direct, standard = rows
    assert [c['source']['model_start'] for c in direct['previous_chunks']] == [0, 40]
    assert [c['source']['model_start'] for c in standard['previous_chunks']] == [40, 80]
    assert direct['feature_source']['model_start'] == 80
    assert standard['feature_source']['model_start'] == 120
    assert all(c['chosen_length'] == 48 for r in rows for c in r['previous_chunks'])
    assert feature_matrix([direct], True).shape == (1, 13)
    assert not direct['measured']
    payload = {'measured': False, 'rows': rows + rows, 'automatic_lambda_selection_allowed': False}
    with pytest.raises(SchedulerError, match='automatic lambda'):
        train_payload(payload)
    saved = train_payload(payload, penalty=0, allow_constant_label=True, steps=2)
    assert set(saved) == {'previous_accepted', 'standard_pass'}
    assert all(not s['measured'] for s in saved.values())
    assert set(saved['previous_accepted']['models']) == {'linear', 'mlp', 'history_mlp', 'history_tree'}


def test_missing_history_padding(tmp_path):
    spec, job = fixture(tmp_path/'train', prefix=1)
    rows = export_boundary(job['output'], spec, job['ground_truth'], 1, synthetic=True)
    assert rows[0]['previous_chunks'] == []
    np.testing.assert_array_equal(feature_matrix(rows[:1], True)[0,3:], np.zeros(10))
    assert len(rows[1]['previous_chunks']) == 1
    np.testing.assert_array_equal(feature_matrix(rows[1:], True)[0,3:8], np.zeros(5))


@pytest.mark.parametrize('mutation', ['state', 'score', 'cost', 'snapshot', 'attempt', 'history', 'query'])
def test_tampering_rejected(tmp_path, mutation):
    spec, job = fixture(tmp_path/'train')
    root = Path(job['output'])
    path = root/'run.json'
    value = json.loads(path.read_text())
    if mutation == 'state': value['incoming_state_id'] = 'wrong'
    elif mutation == 'score': value['scoring_frame_ids'] = [1239]
    elif mutation == 'snapshot':
        with (root/'incoming_state.npz').open('ab') as stream: stream.write(b'tampered')
    elif mutation in {'cost', 'history', 'attempt'}:
        events = [json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
        if mutation == 'cost': events[1]['costs']['runtime_s'] += 10
        elif mutation == 'history': events[3]['input_state_id'] = 'future'
        else: events.append({'event': 'pass_started', 'stage': 'branch_64', 'pass_index': 99})
        (root/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    elif mutation == 'query':
        gt = json.loads(Path(job['ground_truth']).read_text()); gt['query_ids'].reverse()
        write(Path(job['ground_truth']), gt)
    write(path, value)
    with pytest.raises(ValueError):
        export_boundary(root, spec, job['ground_truth'], 3, synthetic=True)


def test_split_isolation_failures_and_measured_guard(tmp_path):
    train, a = fixture(tmp_path/'train')
    val, b = fixture(tmp_path/'val', split='val', family='synthetic-val')
    declaration = {'families': {'train': ['synthetic-train'], 'val': ['synthetic-val']}, 'jobs': [a,b]}
    payload = export_labels(declaration, synthetic=True)
    assert len(payload['rows']) == 4 and not payload['failures'] and not payload['measured']
    rejected = export_labels(declaration)
    assert not rejected['rows'] and len(rejected['failures']) == 2 and not rejected['measured']
    declaration['families']['val'] += ['synthetic-train']
    with pytest.raises(ValueError, match='overlap'): validate_declaration(declaration)
    declaration['families']['val'] = ['scene_d78_0318_3rd']
    with pytest.raises(ValueError, match='pilot'): validate_declaration(declaration)
    declaration['families']['val'] = ['synthetic-val']
    raw = val.to_dict(); raw['split'] = 'test'; write(Path(b['sequence_manifest']), raw)
    Path(b['ground_truth']).unlink()  # Must reject before attempting this read.
    with pytest.raises(ValueError, match='test split'): export_labels(declaration, synthetic=True)


def test_planner_exact_bounded_calls_and_frozen_inputs(tmp_path):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'scripts/plan_scheduler_collection.py'
    spec = importlib.util.spec_from_file_location('label_planner', path)
    planner = importlib.util.module_from_spec(spec); spec.loader.exec_module(planner)
    declaration = {'families': {'train': ['synthetic-a', 'synthetic-b'],
                               'val': ['synthetic-c', 'synthetic-d']}, 'jobs': []}
    for split, families in declaration['families'].items():
        for family in families:
            manifest = replace(make_manifest(200), split=split, scene_family_id=family, sequence_id=family)
            folder = tmp_path/family; folder.mkdir()
            write(folder/'manifest.json', manifest.to_dict())
            write(folder/'inputs.json', {'synthetic': True})
            write(folder/'gt.json', GroundTruth('0.1', family, manifest.coordinate_frame,
                manifest.frame_ids, [q.query_id for q in manifest.queries],
                np.ones((200, 2, 3)), np.ones((200, 2), dtype=bool),
                np.ones((200, 2), dtype=bool)).to_dict())
            for prefix in (1,2,3):
                declaration['jobs'].append({'sequence_manifest': str(folder/'manifest.json'),
                    'input_manifest': str(folder/'inputs.json'), 'ground_truth': str(folder/'gt.json'),
                    'output': str(folder/f'b{prefix}'), 'prefix_chunks': prefix})
    plan = planner.plan(declaration)
    assert plan['point4d_calls'] == 144
    assert [j['point4d_calls'] for j in plan['jobs'][:3]] == [14,12,10]
    assert all(len(j['input_hashes']) == 3 for j in plan['jobs'])
    assert plan['jobs'][0]['command'][-3] == '1104'


def test_export_cli_outputs_explicit_synthetic_and_failure_status(tmp_path):
    import subprocess
    _, train = fixture(tmp_path/'train')
    _, val = fixture(tmp_path/'val', split='val', family='synthetic-val')
    declaration = {'families': {'train': ['synthetic-train'], 'val': ['synthetic-val']}, 'jobs': [train,val]}
    path = tmp_path/'declaration.json'; write(path, declaration)
    script = Path(__file__).resolve().parents[1]/'scripts/export_scheduler_labels.py'
    result = subprocess.run([sys.executable, str(script), '--declaration', str(path),
                             '--out', str(tmp_path/'rows.json'), '--synthetic'], capture_output=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads((tmp_path/'rows.json').read_text())
    assert not payload['measured'] and len(payload['rows']) == 4
    run_path = Path(val['output'])/'run.json'; run = json.loads(run_path.read_text())
    run['status'] = 'failed'; write(run_path, run)
    result = subprocess.run([sys.executable, str(script), '--declaration', str(path),
                             '--out', str(tmp_path/'failed.json'), '--synthetic'], capture_output=True)
    assert result.returncode == 2
    payload = json.loads((tmp_path/'failed.json').read_text())
    assert len(payload['failures']) == 1 and len(payload['rows']) == 2
    with pytest.raises(SchedulerError, match='failed boundaries'):
        train_payload(payload, penalty=0)


def test_stale_branch_contract_is_rejected(tmp_path):
    spec, job = fixture(tmp_path/'train')
    path = Path(job['output'])/'branch_32/chunk_result.json'
    raw = json.loads(path.read_text())
    raw['trajectories_global'][-1][0][0] += 1
    write(path, raw)
    with pytest.raises(ValueError, match='executed raw passes'):
        export_boundary(job['output'], spec, job['ground_truth'], 3, synthetic=True)


def test_six_way_export_and_causal_history(tmp_path):
    lengths = (32,48,64,80,96,128)
    spec, job = fixture(tmp_path/'six', lengths=lengths)
    rows = export_boundary(job['output'], spec, job['ground_truth'], 3, synthetic=True)
    assert len(rows) == 2
    for row in rows:
        assert row['candidate_lengths'] == list(lengths)
        assert all(f'error_{n}' in row for n in lengths)
        assert set(row['memory_gib']) == set(map(str,lengths))
        assert min(row['scoring_frame_ids']) == spec.frame_ids[120+128]
        assert all(c['chosen_length']==48 for c in row['previous_chunks'])
        assert not row['measured']
        assert row['candidate_start_frame'] == spec.frame_ids[120]
        assert row['incoming_completed_through_frame'] == spec.frame_ids[127]
        assert row['scoring_interval_inclusive'] == [spec.frame_ids[248],spec.frame_ids[-1]]
        assert set(row['scoring_details']) == set(map(str,lengths))
        assert all(len(value)==64 for value in row['exporter_source_hashes'].values())
    saved=train_payload({'rows':rows*2}, penalty=0, allow_constant_label=True, steps=2)
    from adaptive_point4d.scheduler import load_model
    for group in saved.values():
        assert group['lengths'] == list(lengths)
        for raw in group['models'].values():
            model=load_model(raw)
            assert model.predict(feature_matrix(rows, raw['history'])).shape == (2,6)
    bad=[dict(row, candidate_lengths=[32,48,64]) for row in rows]
    with pytest.raises(SchedulerError, match='undeclared'):
        train_payload({'rows':bad*2}, penalty=0, allow_constant_label=True, steps=2)


def test_six_way_missing_branch_rejected(tmp_path):
    spec, job = fixture(tmp_path/'six', lengths=(32,48,64,80,96,128))
    path=Path(job['output'])/'triple_record.json'
    value=json.loads(path.read_text()); del value['branch_128']; write(path,value)
    with pytest.raises((ValueError, KeyError)):
        export_boundary(job['output'], spec, job['ground_truth'], 3, synthetic=True)


@pytest.mark.parametrize('alias',['r4_new_f','robot4','character4','scene_d78','scene_d78_ego1'])
def test_pilot_aliases_cannot_enter_declaration(alias):
    with pytest.raises(ValueError,match='pilot'):
        validate_declaration({'families':{'train':[alias],'val':['independent']},'jobs':[]})


def test_annotation_preflight_rejects_empty_later_interval_not_occlusion(tmp_path):
    from adaptive_point4d.scheduler_labels import validate_scoring_annotations
    spec, job = fixture(tmp_path/'annotations', lengths=(32,48,64,80,96,128))
    path = Path(job['ground_truth']); gt = json.loads(path.read_text())
    gt['visibility'] = np.zeros_like(gt['valid'], dtype=bool).tolist()
    write(path, gt)
    assert validate_scoring_annotations(spec, path, 3)['n_valid'] > 0
    start = 40*3+128
    gt['valid'][start:] = np.zeros_like(gt['valid'][start:], dtype=bool).tolist()
    write(path, gt)
    with pytest.raises(ValueError, match='no valid scoring annotations'):
        validate_scoring_annotations(spec, path, 3)
    with pytest.raises(ValueError, match='test annotations forbidden'):
        validate_scoring_annotations(replace(spec, split='test'), tmp_path/'does-not-exist', 3)
