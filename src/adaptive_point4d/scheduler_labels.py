"""Audited same-state labels. Only train/val annotations are opened."""
from pathlib import Path
import json
import hashlib
import re
import numpy as np

from .contracts import SequenceManifest, GroundTruth, load_triple_record, validate_split_isolation
from .metrics import score_chunk_result
from .inputs import validate_prepared_input_hashes
from .paired_runner import aggregate_pass_costs
from types import SimpleNamespace
from .features import extract_confidence_features
from .triple_features import _scoped_result, _completion

FEATURES = ('confidence_median', 'confidence_lower_quantile', 'low_confidence_fraction')
PILOTS = ('r4_new_f', 'scene_d78_0318_3rd')


def is_pilot(value):
    normalized = re.sub('[^a-z0-9]', '', value.lower())
    return ('scened78' in normalized or 'r4newf' in normalized or
            re.fullmatch(r'(?:r4|robot4|character4)(?:newf|f)?', normalized) is not None)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_declaration(declaration):
    """Explicit family membership, no implicit split assignment or test inputs."""
    families = declaration['families']
    if set(families) != {'train', 'val'} or any(not families[k] for k in families):
        raise ValueError('declare nonempty train and val families only')
    if set(families['train']) & set(families['val']):
        raise ValueError('scene family overlap')
    for family in families['train'] + families['val']:
        if is_pilot(family):
            raise ValueError('pilot family excluded')
    manifests = []
    sequences = {}
    outputs = set()
    identities = set()
    for job in declaration['jobs']:
        manifest = SequenceManifest.from_dict(read(job['sequence_manifest']))
        if manifest.manifest_version not in ('0.2', '0.3') or manifest.frame_ids != list(range(manifest.frame_ids[0], manifest.frame_ids[0]+len(manifest.frame_ids))):
            raise ValueError('need version 0.2 and contiguous source frames')
        if manifest.split not in families or manifest.scene_family_id not in families[manifest.split]:
            raise ValueError('undeclared family or test split')
        if is_pilot(manifest.sequence_id) or is_pilot(manifest.scene_family_id):
            raise ValueError('pilot excluded')
        if type(job['prefix_chunks']) is not int or job['prefix_chunks'] < 1:
            raise ValueError('positive prefix_chunks required')
        if manifest.sequence_id in sequences and sequences[manifest.sequence_id] != (manifest.scene_family_id, manifest.split):
            raise ValueError('sequence appears under conflicting families/splits')
        sequences[manifest.sequence_id] = (manifest.scene_family_id, manifest.split)
        destination = str(Path(job['output']).resolve())
        if destination in outputs:
            raise ValueError('duplicate output directory')
        outputs.add(destination)
        identity = (manifest.sequence_id, job['prefix_chunks'])
        if identity in identities:
            raise ValueError('duplicate boundary')
        identities.add(identity)
        manifests.append(manifest)
    validate_split_isolation(manifests)
    if {m.split for m in manifests} != {'train', 'val'}:
        raise ValueError('jobs must cover train and val')
    return manifests


def validate_scoring_annotations(manifest, ground_truth_path, prefix_chunks):
    """Check label availability, never an inference feature or an error-based filter."""
    if manifest.split not in ('train', 'val'):
        raise ValueError('test annotations forbidden during collection preparation')
    gt = GroundTruth.from_dict(read(ground_truth_path))
    queries = [q.query_id for q in manifest.queries]
    if (gt.sequence_id != manifest.sequence_id or gt.query_ids != queries
            or gt.coordinate_frame != manifest.coordinate_frame):
        raise ValueError('ground truth identity mismatch')
    frames = manifest.frame_ids[40 * prefix_chunks + max(manifest.lengths):]
    lookup = {frame: i for i, frame in enumerate(gt.frame_ids)}
    if not frames or any(frame not in lookup for frame in frames):
        raise ValueError('missing scoring frames in annotations')
    indices = [lookup[frame] for frame in frames]
    valid = gt.valid[indices] & np.isfinite(gt.trajectories[indices]).all(axis=-1)
    count = int(valid.sum())
    if count == 0:
        raise ValueError('no valid scoring annotations for declared frames and queries')
    return {'scoring_interval_inclusive': [frames[0], frames[-1]], 'n_valid': count}


def export_boundary(folder, manifest, ground_truth_path, prefix_chunks, *, synthetic=False):
    folder = Path(folder).resolve()
    run = read(folder / 'run.json')
    validate_prepared_input_hashes(run.get('input',{}))
    if run.get('status') != 'completed' or run.get('dry_run'):
        raise ValueError('boundary is incomplete')
    if run['sequence_manifest'] != manifest.to_dict() or run['prefix_chunks'] != prefix_chunks:
        raise ValueError('declared manifest/prefix differs from execution')
    if not synthetic and (run.get('runner_dirty') is not False or not run.get('runner_commit') or not run.get('hardware', {}).get('checkpoint_sha256') or run.get('hardware', {}).get('backend_kind') != 'point4d_cuda'):
        raise ValueError('real export requires clean source and checkpoint identity')
    triple = load_triple_record(folder / 'triple_record.json')
    if triple.continuation_policy != 'fixed_48_overlap_8':
        raise ValueError('unexpected continuation')
    if triple.incoming_state_id != run['incoming_state_id'] or triple.scoring_frame_ids != run['scoring_frame_ids']:
        raise ValueError('run/triple state or scoring mismatch')
    if triple.sequence_id != manifest.sequence_id or triple.query_ids != [q.query_id for q in manifest.queries]:
        raise ValueError('sequence/query mismatch')
    if min(triple.scoring_frame_ids) <= max(b.candidate_end for b in triple.branches.values()):
        raise ValueError('score only common later frames after every candidate')
    ledger = read(folder / 'pass_ledger.json')
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    if any(e['event'] == 'pass_failed' for e in events):
        raise ValueError('failed pass cannot enter training')
    if len(ledger['shared_prefix']) != prefix_chunks:
        raise ValueError('prefix history differs')
    # Every attempted pass must have exactly one completion; preserve all costs.
    starts = [(e['stage'], e['pass_index']) for e in events if e['event'] == 'pass_started']
    expected = [(stage, i) for stage, entries in ledger.items() for i in range(len(entries))]
    if sorted(starts) != sorted(expected):
        raise ValueError('attempt ledger incomplete')
    if set(ledger) != {'shared_prefix', *(f'branch_{n}' for n in manifest.lengths)}:
        raise ValueError('unexpected pass stages')
    completed = [(e['stage'], e['pass_index']) for e in events if e['event'] == 'pass_completed']
    if sorted(completed) != sorted(expected):
        raise ValueError('completion ledger incomplete')
    for stage, entries in ledger.items():
        if not entries:
            raise ValueError('empty pass stage')
        prior = 'initial' if stage == 'shared_prefix' else triple.incoming_state_id
        for i, entry in enumerate(entries):
            event = _completion(events, stage, i)
            if event['input_state_id'] != prior or event['costs'] != entry['costs']:
                raise ValueError('noncausal state chain or cost mismatch')
            if not synthetic and entry['costs'].get('measured') is not True:
                raise ValueError('unmeasured pass in real collection')
            if entry.get('input_state_id') not in (None, prior):
                raise ValueError('ledger incoming state differs')
            if (event['start'], event['end']) != (entry['start'], entry['end']):
                raise ValueError('event window differs')
            raw_path = folder / f'{stage}/pass_{i:03d}.npz'
            if entry['raw_output'] != str(raw_path.relative_to(folder)):
                raise ValueError('redirected raw pass')
            with np.load(raw_path, allow_pickle=False) as raw:
                if raw['frame_ids'].tolist() != list(range(entry['start'], entry['end'] + 1)):
                    raise ValueError('raw frame identities differ')
                if raw['model_frame_ids'].tolist() != list(range(entry['model_start'], entry['model_end'] + 1)):
                    raise ValueError('raw model frame identities differ')
                if not np.isfinite(raw['traj_global']).all():
                    raise ValueError('nonfinite raw predictions')
            prior = event['output_state_id']
        if stage == 'shared_prefix' and prior != triple.incoming_state_id:
            raise ValueError('prefix state differs')
    snapshot = read(folder / 'incoming_state.json')
    if snapshot['state_id'] != triple.incoming_state_id or snapshot['sha256'] != sha(folder / 'incoming_state.npz'):
        raise ValueError('saved state identity/hash mismatch')

    # Independently reconstruct the pinned smooth-overlap output from raw passes.
    # This catches stale/edited branch contracts, not merely mismatched IDs.
    def replay(entries, initial=None):
        count, queries = len(manifest.frame_ids), len(manifest.queries)
        traj = np.full((count, queries, 3), np.nan, dtype=np.float32)
        conf = np.full((count, queries), np.nan, dtype=np.float32)
        if initial is not None:
            traj[:len(initial[0])] = initial[0]
            conf[:len(initial[1])] = initial[1]
        for entry in entries:
            with np.load(folder / entry['raw_output'], allow_pickle=False) as raw:
                for local, frame in enumerate(range(entry['model_start'], entry['model_end'] + 1)):
                    if np.isnan(traj[frame, 0, 0]):
                        traj[frame], conf[frame] = raw['traj_global'][local], raw['confidence'][local]
                    else:
                        weight = local / 7
                        traj[frame] = (1-weight)*traj[frame] + weight*raw['traj_global'][local]
                        conf[frame] = (1-weight)*conf[frame] + weight*raw['confidence'][local]
        end = entries[-1]['model_end'] + 1
        return traj[:end], conf[:end]

    prefix_arrays = replay(ledger['shared_prefix'])
    with np.load(folder / 'incoming_state.npz', allow_pickle=False) as state:
        if not np.array_equal(state['traj'], prefix_arrays[0]) or not np.array_equal(state['conf'], prefix_arrays[1]):
            raise ValueError('saved incoming state differs from executed prefix')
        digest = hashlib.sha256()
        digest.update(snapshot['session_id'].encode())
        digest.update(_completion(events, 'shared_prefix', prefix_chunks-1)['input_state_id'].encode())
        digest.update(b'48')
        digest.update(state['traj'].tobytes())
        digest.update(state['conf'].tobytes())
        if digest.hexdigest() != snapshot['state_id']:
            raise ValueError('saved state content does not produce state_id')
    for length, branch in triple.branches.items():
        reconstructed = replay(ledger[f'branch_{length}'], prefix_arrays)
        start = ledger[f'branch_{length}'][0]['model_start']
        if not np.array_equal(reconstructed[0][start:], branch.trajectories_global) or not np.array_equal(reconstructed[1][start:], branch.confidence):
            raise ValueError('branch contract differs from executed raw passes')

    def chunk(stage, index, availability):
        event = _completion(events, stage, index)
        result, provenance = _scoped_result(folder, run, manifest, ledger[stage][index], event,
                                            stage=stage, index=index, availability=availability)
        values = extract_confidence_features(result, availability).to_dict()
        if any(values[k] is None or not np.isfinite(values[k]) for k in FEATURES):
            raise ValueError('missing confidence')
        return {**{k: values[k] for k in FEATURES}, 'chosen_length': result.length,
                'source': provenance}

    accepted = [chunk('shared_prefix', i, 'previous_accepted') for i in range(prefix_chunks)]
    standard = chunk('branch_48', 0, 'standard_pass')
    gt = GroundTruth.from_dict(read(ground_truth_path))
    if gt.sequence_id != manifest.sequence_id or gt.query_ids != triple.query_ids or gt.coordinate_frame != manifest.coordinate_frame:
        raise ValueError('ground truth identity mismatch')
    errors, memory, branch_costs, scoring_details = {}, {}, {}, {}
    for length, branch in triple.branches.items():
        if not synthetic:
            branch.costs.require_measured()
        entries = ledger[f'branch_{length}']
        if len(entries) != len(branch.windows):
            raise ValueError('branch window/pass count mismatch')
        if aggregate_pass_costs([SimpleNamespace(costs=e['costs']) for e in entries]).to_dict() != branch.costs.to_dict():
            raise ValueError('branch aggregate cost mismatch')
        for entry, window in zip(entries, branch.windows):
            if (entry['start'], entry['end'], entry['length']) != (window.start, window.end, window.length):
                raise ValueError('branch scoring windows differ from executed passes')
        if _completion(events, f'branch_{length}', len(entries)-1)['output_state_id'] != branch.state_id:
            raise ValueError('branch final state mismatch')
        score = score_chunk_result(branch, gt, triple.scoring_frame_ids, triple.query_ids).to_dict()
        indices = [branch.frame_ids.index(frame) for frame in triple.scoring_frame_ids]
        if not score['n_valid']:
            raise ValueError('no valid scoring annotations for declared frames and queries')
        if score['n_missing_pred'] or score['epe'] is None or not np.isfinite(branch.trajectories_global[indices]).all():
            raise ValueError('incomplete aligned scoring coverage')
        scoring_details[str(length)] = {key: score[key] for key in ('epe','scale','scale_defined','n_valid','n_missing_pred')}
        errors[f'error_{length}'] = score['epe']
        # Candidate-only peak for legacy trainer; full continuation peak retained separately.
        costs = ledger[f'branch_{length}'][0]['costs']
        peak = costs.get('peak_cuda_allocated_bytes')
        if peak is None or not np.isfinite(peak) or peak < 0:
            raise ValueError('missing candidate peak memory')
        memory[str(length)] = peak / 2**30
        branch_costs[str(length)] = branch.costs.to_dict()
    files = [p for p in folder.rglob('*') if p.is_file()]
    hashes = {str(p.relative_to(folder)): sha(p) for p in files}
    base = dict(candidate_lengths=list(manifest.lengths), sequence_id=manifest.sequence_id, scene_family_id=manifest.scene_family_id,
                split=manifest.split, boundary_index=prefix_chunks, state_id=triple.incoming_state_id,
                query_ids=triple.query_ids, frame_ids=manifest.frame_ids,
                scoring_frame_ids=triple.scoring_frame_ids, continuation_policy=triple.continuation_policy,
                scoring_interval_inclusive=[triple.scoring_frame_ids[0],triple.scoring_frame_ids[-1]],
                candidate_start_frame=triple.branch_48.candidate_start,
                incoming_completed_through_frame=manifest.frame_ids[snapshot['end_frame']],
                prefix_chunks=prefix_chunks, scoring_details=scoring_details,
                scoring_protocol='3D EPE on valid annotations; one median GT/predicted norm scale per branch on the identical later scoring set',
                scoring_numpy_version=np.__version__,
                exporter_source_hashes={name:sha(Path(__file__).parent/name) for name in
                    ('scheduler_labels.py','metrics.py','contracts.py','features.py','triple_features.py')},
                prefix_policy='fixed_48_overlap_8', memory_gib=memory, **errors,
                branch_costs=branch_costs, pass_ledger=ledger, source_hashes=hashes,
                ground_truth_sha256=sha(ground_truth_path), runner_commit=run.get('runner_commit'),
                hardware=run.get('hardware'), measured=not synthetic)
    rows = []
    for availability, current, previous in [
        ('previous_accepted', accepted[-1], accepted[:-1][-2:]),
        ('standard_pass', standard, accepted[-2:]),
    ]:
        rows.append({**base, 'availability': availability,
                     **{k: current[k] for k in FEATURES}, 'feature_source': current['source'],
                     'previous_chunks': previous})
    return rows


def export_labels(declaration, *, synthetic=False):
    manifests = validate_declaration(declaration)  # Before opening any annotation/score.
    rows, failures = [], []
    for job, manifest in zip(declaration['jobs'], manifests):
        try:
            if not synthetic:
                if set(job.get('input_hashes', {})) != {'input_manifest', 'sequence_manifest', 'ground_truth'}:
                    raise ValueError('real export needs the frozen planner input hashes')
                for key, expected_hash in job['input_hashes'].items():
                    if sha(job[key]) != expected_hash:
                        raise ValueError('frozen input changed: ' + key)
                run = read(Path(job['output']) / 'run.json')
                if run.get('input', {}).get('spec') != read(job['input_manifest']):
                    raise ValueError('executed input manifest differs from frozen declaration')
            rows.extend(export_boundary(job['output'], manifest, job['ground_truth'], job['prefix_chunks'], synthetic=synthetic))
        except Exception as error:
            folder = Path(job['output'])
            failures.append({'sequence_id': manifest.sequence_id, 'boundary_index': job['prefix_chunks'],
                             'error': str(error), 'output': str(folder),
                             'artifact_hashes': {str(p.relative_to(folder)): sha(p) for p in folder.rglob('*') if p.is_file()}})
    return {'schema_version': 'scheduler-labels-v1', 'measured': bool(rows) and not synthetic,
            'synthetic': synthetic, 'objective_status': 'requires_user_choice',
            'automatic_lambda_selection_allowed': False, 'rows': rows, 'failures': failures,
            'families': declaration['families'],
            'declaration_sha256': hashlib.sha256(json.dumps(declaration, sort_keys=True).encode()).hexdigest()}
