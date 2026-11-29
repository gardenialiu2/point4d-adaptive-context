"""CPU-only rescoring of the 20 saved validation boundaries; no model fitting."""
import argparse
import collections
import csv
import hashlib
import io
import json
import pathlib
import sys
import tarfile

import numpy as np

LENGTHS = [32, 48, 64, 80, 96, 128]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--collection-root', type=pathlib.Path, required=True)
    ap.add_argument('--evaluation-repo', type=pathlib.Path, required=True)
    ap.add_argument('--output', type=pathlib.Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        'scope': 'All 20 original validation boundaries from two videos, not held-out test data',
        'lengths': LENGTHS,
        'primary_comparison': 'Original delayed window versus every new frame after the completed prefix',
        'additional_window': 'After the shortest candidate, to cover the originally discussed 192-frame example',
        'alignment': 'Re-estimate the original per-branch median norm scale on each scoring window',
        'control': 'Also score added frames using the original delayed-window scale held fixed',
        'metrics': ['best-length changes', 'rank correlation', 'regret of delayed-window winner on alternative window'],
        'cost_check': 'Recorded candidate peak memory, candidate seconds per new frame, and candidate-plus-fixed48-continuation runtime',
        'inference': 'No new GPU runs, retraining, lambda selection, or deployed-policy performance claims',
    }
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    sys.path.insert(0, str(args.evaluation_repo.resolve() / 'src'))
    from adaptive_point4d.metrics import sequence_scale, score_prediction
    from adaptive_point4d.contracts import GroundTruth

    root = args.collection_root
    labels_path = root / 'split-results/val/previous_accepted.json'
    labels_bytes = labels_path.read_bytes()
    labels = json.loads(labels_bytes)
    assert len(labels) == 20 and len({x['sequence_id'] for x in labels}) == 2
    by_hash = {x['source_hashes']['run.json']: x for x in labels}
    manifest = json.loads((root / 'split-results/val/manifest.json').read_text())
    branch_rows, boundary_rows, receipts = [], [], []
    seen, max_reproduction_error, max_official_error = set(), 0., 0.
    for ai, item in enumerate(manifest['boundary_archives']):
        archive = root / 'backups' / item['path']
        archive_bytes = archive.read_bytes()
        assert sha(archive_bytes) == item['sha256']
        wanted = {'boundary/run.json', 'boundary/pass_ledger.json', 'inputs/ground_truth.json'}
        wanted |= {f'boundary/branch_{length}/tracks.npz' for length in LENGTHS}
        data = {}
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode='r|gz') as tf:
            for member in tf:
                if member.name in wanted:
                    data[member.name] = tf.extractfile(member).read()
        assert set(data) == wanted
        run_hash = sha(data['boundary/run.json'])
        label = by_hash[run_hash]
        key = (label['sequence_id'], label['boundary_index'])
        assert key not in seen
        seen.add(key)
        assert sha(data['inputs/ground_truth.json']) == label['ground_truth_sha256']
        run = json.loads(data['boundary/run.json'])
        ledger = json.loads(data['boundary/pass_ledger.json'])
        gt = GroundTruth.from_dict(json.loads(data['inputs/ground_truth.json']))
        assert gt.sequence_id == label['sequence_id'] and gt.query_ids == label['query_ids']
        assert gt.frame_ids == list(range(1000))
        new_start = label['incoming_completed_through_frame'] + 1
        late_start = label['scoring_frame_ids'][0]
        shortest_start = label['candidate_start_frame'] + 32
        assert late_start == label['candidate_start_frame'] + 128
        starts = {'delayed': late_start, 'all_new': new_start, 'after_shortest': shortest_start}
        errors = {w: [] for w in starts}
        fixed_errors = {w: [] for w in starts}
        scales = {w: [] for w in starts}
        cost_rows = []
        for length in LENGTHS:
            with np.load(io.BytesIO(data[f'boundary/branch_{length}/tracks.npz']), allow_pickle=False) as z:
                pred, frames = z['traj'].copy(), z['frame_ids'].copy()
                assert z['query_ids'].tolist() == gt.query_ids
            assert frames.tolist() == list(range(label['candidate_start_frame'], 1000))
            truth = gt.trajectories[frames]
            valid = gt.valid[frames] & np.isfinite(truth).all(axis=-1)
            present = np.isfinite(pred).all(axis=-1)
            assert not np.any(valid & ~present), 'Missing predictions require explicit treatment'
            late_mask = (frames >= late_start)[:, None] & valid & present
            late_scale, defined = sequence_scale(pred, truth, late_mask)
            assert defined
            for window, start in starts.items():
                mask = (frames >= start)[:, None] & valid & present
                scale, defined = sequence_scale(pred, truth, mask)
                assert defined and mask.any()
                distance = np.linalg.norm(pred * scale - truth, axis=-1)
                epe = float(distance[mask].mean())
                fixed_epe = float(np.linalg.norm(pred * late_scale - truth, axis=-1)[mask].mean())
                errors[window].append(epe)
                fixed_errors[window].append(fixed_epe)
                scales[window].append(scale)
                if window == 'delayed':
                    diff = abs(epe - label[f'error_{length}'])
                    max_reproduction_error = max(max_reproduction_error, diff)
                    assert diff < 1e-6, (key, length, diff)
                if ai == 0:
                    official = score_prediction(pred, frames.tolist(), gt, list(range(start, 1000)), gt.query_ids)
                    diff = abs(epe - official.epe)
                    max_official_error = max(max_official_error, diff)
                    assert diff < 1e-10
                first_pass = ledger[f'branch_{length}'][0]
                assert first_pass['length'] == length
                costs = first_pass['costs']
                runtime = costs['runtime_s']
                whole_runtime = sum(p['costs']['runtime_s'] for p in ledger[f'branch_{length}'])
                branch_rows.append({
                    'sequence': key[0], 'boundary': key[1], 'window': window,
                    'start': start, 'end': 999, 'length': length,
                    'epe_m': epe, 'scale': scale, 'epe_delayed_scale_m': fixed_epe,
                    'valid_point_frames': int(mask.sum()),
                    'peak_gib': costs['peak_cuda_allocated_bytes'] / 1024**3,
                    'candidate_seconds': runtime,
                    'candidate_seconds_per_new_frame': runtime / (length - 8),
                    'branch_seconds': whole_runtime,
                })
            cost_rows.append((costs['peak_cuda_allocated_bytes'] / 1024**3, runtime / (length - 8), whole_runtime))
        delayed = np.array(errors['delayed'])
        original_best = int(np.argmin(delayed))
        rank_a = np.argsort(np.argsort(delayed))
        boundary = {'sequence': key[0], 'boundary': key[1], 'new_start': new_start,
                    'delayed_start': late_start, 'excluded_frames': late_start-new_start,
                    'new_frames': 1000-new_start, 'original_best': LENGTHS[original_best]}
        for window in ['all_new', 'after_shortest']:
            alt = np.array(errors[window])
            fixed = np.array(fixed_errors[window])
            best, fixed_best = int(np.argmin(alt)), int(np.argmin(fixed))
            boundary.update({
                f'{window}_best': LENGTHS[best],
                f'{window}_changed': best != original_best,
                f'{window}_regret_m': float(alt[original_best]-alt[best]),
                f'{window}_rank_correlation': float(np.corrcoef(rank_a, np.argsort(np.argsort(alt)))[0,1]),
                f'{window}_fixed_scale_best': LENGTHS[fixed_best],
                f'{window}_fixed_scale_changed': fixed_best != original_best,
                f'{window}_fixed_scale_regret_m': float(fixed[original_best]-fixed[fixed_best]),
                f'{window}_penalized_best': LENGTHS[int(np.argmin(alt + .05*np.array([label['memory_gib'][str(l)] for l in LENGTHS])))],
            })
        boundary['delayed_penalized_best'] = LENGTHS[int(np.argmin(delayed+.05*np.array([label['memory_gib'][str(l)] for l in LENGTHS])))]
        boundary['lowest_memory_length'] = LENGTHS[int(np.argmin(np.array(cost_rows)[:,0]))]
        boundary['lowest_candidate_time_per_frame_length'] = LENGTHS[int(np.argmin(np.array(cost_rows)[:,1]))]
        boundary['lowest_branch_runtime_length'] = LENGTHS[int(np.argmin(np.array(cost_rows)[:,2]))]
        boundary_rows.append(boundary)
        receipts.append({'sequence': key[0], 'boundary': key[1], 'archive': str(archive.resolve()),
                         'archive_sha256': item['sha256'], 'run_sha256': run_hash,
                         'ground_truth_sha256': label['ground_truth_sha256'], 'gpu': run.get('hardware',{}).get('gpu')})
        print(f'Completed {ai+1}/20: {key[0]} boundary {key[1]}', flush=True)
    assert len(seen) == 20
    def summarize(rows, window):
        regret = [r[f'{window}_regret_m'] for r in rows]
        return {'n': len(rows), 'winner_changes': sum(r[f'{window}_changed'] for r in rows),
                'mean_regret_m': float(np.mean(regret)), 'max_regret_m': float(max(regret)),
                'median_rank_correlation': float(np.median([r[f'{window}_rank_correlation'] for r in rows])),
                'fixed_scale_winner_changes': sum(r[f'{window}_fixed_scale_changed'] for r in rows),
                'fixed_scale_mean_regret_m': float(np.mean([r[f'{window}_fixed_scale_regret_m'] for r in rows])),
                'penalized_winner_changes': sum(r[f'{window}_penalized_best'] != r['delayed_penalized_best'] for r in rows)}
    summary = {'protocol': protocol, 'numpy_version': np.__version__,
               'labels_sha256': sha(labels_bytes), 'max_original_label_difference_m': max_reproduction_error,
               'max_official_scorer_difference_m': max_official_error,
               'comparison': {w: summarize(boundary_rows,w) for w in ['all_new','after_shortest']},
               'by_video': {s:{w:summarize([r for r in boundary_rows if r['sequence']==s],w)
                              for w in ['all_new','after_shortest']} for s in sorted({r['sequence'] for r in boundary_rows})},
               'cost_summary': {},
               'excluded_frame_fraction_mean': float(np.mean([r['excluded_frames']/r['new_frames'] for r in boundary_rows]))}
    for length in LENGTHS:
        rs = [r for r in branch_rows if r['length']==length and r['window']=='delayed']
        summary['cost_summary'][str(length)] = {k:float(np.mean([r[k] for r in rs])) for k in
            ['peak_gib','candidate_seconds','candidate_seconds_per_new_frame','branch_seconds']}
        summary['cost_summary'][str(length)]['mean_branch_runtime_ratio_vs48'] = float(np.mean([
            r['branch_seconds']/next(x['branch_seconds'] for x in branch_rows if x['sequence']==r['sequence'] and x['boundary']==r['boundary'] and x['window']=='delayed' and x['length']==48) for r in rs]))
    for field in ['original_best','all_new_best','lowest_memory_length','lowest_candidate_time_per_frame_length','lowest_branch_runtime_length']:
        summary[field+'_histogram'] = dict(collections.Counter(str(r[field]) for r in boundary_rows))
    for name, rows in [('branch_scores',branch_rows), ('boundaries',boundary_rows)]:
        with (args.output/f'{name}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'source_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
