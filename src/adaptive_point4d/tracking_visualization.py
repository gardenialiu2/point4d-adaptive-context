"""Inspect saved predictions and attempted schedules; never load RGB or labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import ChunkResult


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_saved_run(directory, *, max_queries=6):
    """Validate indexed exports before plotting, retaining rejected policy passes."""
    directory = Path(directory)
    if type(max_queries) is not int or max_queries < 1:
        raise ValueError('max_queries must be a positive integer')
    run = json.loads((directory / 'run.json').read_text())
    if run.get('status') != 'completed' or run.get('dry_run'):
        raise ValueError('Tracking inspection requires a completed run')
    result = ChunkResult.from_dict(json.loads((directory / 'chunk_result.json').read_text()))
    with np.load(directory / 'tracks.npz', allow_pickle=False) as arrays:
        frames, queries = arrays['frame_ids'].tolist(), arrays['query_ids'].astype(str).tolist()
        traj, conf = arrays['traj'].copy(), arrays['conf'].copy()
        if not np.array_equal(arrays['model_frame_ids'], np.arange(len(frames))):
            raise ValueError('Model frame mapping must be contiguous from zero')
        if frames != result.frame_ids or queries != result.query_ids:
            raise ValueError('Track/result frame or query identities differ')
        if (not np.array_equal(traj, result.trajectories_global, equal_nan=True)
                or not np.array_equal(conf, result.confidence, equal_nan=True)):
            raise ValueError('Track/result predictions differ')
    if not np.isfinite(traj).all() or not np.isfinite(conf).all():
        raise ValueError('Nonfinite predictions require a failure investigation before plotting')
    if result.coordinate_frame != 'frame0_camera':
        raise ValueError('Only first-camera predictions are supported')
    if run.get('sequence_id', run.get('input', {}).get('spec', {}).get('sequence_id')) != result.sequence_id:
        raise ValueError('Run/result sequence identities differ')
    policy = run.get('policy', result.config_id)
    if policy != result.config_id:
        raise ValueError('Run/result execution policy identities differ')
    config_id = run.get('config_id', result.config_id)
    effective = run.get('effective_config')
    if effective is not None:
        digest = hashlib.sha256(json.dumps(effective, sort_keys=True, separators=(',', ':'),
                                           allow_nan=False).encode()).hexdigest()
        if (effective.get('config_id') != config_id or effective.get('policy_name') != policy
                or run.get('config_sha256') != digest):
            raise ValueError('Run effective configuration identity or hash differs')
    elif config_id != result.config_id:
        raise ValueError('A custom configuration ID needs matching effective configuration provenance')
    timeline = []
    if 'passes' in run:
        for index, entry in enumerate(run['passes']):
            window = entry['window']
            start, end = window['model_start'], window['model_end']
            if (entry['pass_index'] != index or type(start) is not int or type(end) is not int
                    or not 0 <= start <= end < len(frames)
                    or window['length'] != end - start + 1
                    or window['source_start'] != frames[start] or window['source_end'] != frames[end]
                    or type(entry.get('accepted')) is not bool):
                raise ValueError('Attempted-pass identities or frame mapping differ')
            timeline.append({'pass_index': index, 'model_start': start, 'model_end': end,
                             'source_start': frames[start], 'source_end': frames[end],
                             'length': end - start + 1, 'requested_length': entry['requested_length'],
                             'accepted': entry['accepted'], 'stage': entry['stage']})
        scope = 'All journaled policy passes, including rejected passes'
    else:
        if run.get('chunk_size') not in (32, 48, 64):
            raise ValueError('No supported attempted-pass ledger found')
        for index, entry in enumerate(run.get('costs', {}).get('encoder_calls', [])):
            start, end = entry['start'], entry['end']
            if (type(start) is not int or type(end) is not int or not 0 <= start <= end < len(frames)
                    or entry['length'] != end - start + 1):
                raise ValueError('Baseline encoder window differs from the frame mapping')
            timeline.append({'pass_index': index, 'model_start': start, 'model_end': end,
                             'source_start': frames[start], 'source_end': frames[end],
                             'length': end - start + 1, 'requested_length': run['chunk_size'],
                             'accepted': True, 'stage': 'fixed_upstream'})
        scope = 'Recorded upstream fixed-run encoder calls; no adaptive policy'
    accepted = [(p['source_start'], p['source_end'], p['length']) for p in timeline if p['accepted']]
    expected = [(w.start, w.end, w.length) for w in result.windows]
    if not timeline or accepted != expected or len(timeline) != result.costs.n_passes:
        raise ValueError('Attempted/accepted pass ledger differs from the result schedule or costs')
    selected = sorted(range(len(queries)), key=lambda i: queries[i])
    if len(selected) > max_queries:
        selected = [selected[i] for i in np.linspace(0, len(selected) - 1, max_queries, dtype=int)]
    return {'run': run, 'result': result, 'frames': frames, 'query_ids': queries,
            'trajectories': traj, 'confidence': conf, 'timeline': timeline,
            'timeline_scope': scope, 'selected_columns': selected, 'config_id': config_id,
            'execution_policy': policy}


def render_saved_run(directory, output, *, max_queries=6):
    """Write new PNG/PDF diagnostics and an identity/hash receipt, without labels."""
    directory, requested_output = Path(directory).resolve(), Path(output)
    if requested_output.exists() or requested_output.is_symlink():
        raise FileExistsError(requested_output)
    output = requested_output.resolve()
    inspected = inspect_saved_run(directory, max_queries=max_queries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    result = inspected['result']
    fig = plt.figure(figsize=(12, 8.3), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], wspace=.22)
    ax = fig.add_subplot(grid[0, 0], projection='3d')
    colors = plt.get_cmap('tab10')
    for i, column in enumerate(inspected['selected_columns']):
        xyz = inspected['trajectories'][:, column]
        label = inspected['query_ids'][column]
        ax.plot(*xyz.T, color=colors(i % 10), label=label)
        ax.scatter(*xyz[0], color=colors(i % 10), marker='o', s=20)
        ax.scatter(*xyz[-1], color=colors(i % 10), marker='^', s=24)
    ax.set(xlabel='X (predicted units)', ylabel='Y (predicted units)', zlabel='Z (predicted units)',
           title='First-camera predicted tracks\nCircle=start; triangle=end')
    ax.title.set_fontsize(10)
    ax.tick_params(labelsize=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_fontsize(9)
        axis.labelpad = 2
    ax.legend(loc='upper left', fontsize=6)
    heat = fig.add_subplot(grid[0, 1])
    image = heat.imshow(inspected['confidence'].T, aspect='auto', interpolation='nearest', cmap='viridis')
    heat.set(xlabel='Clip-local frame index', ylabel='Query column in saved order',
             title='Model confidence (native units; uncalibrated)')
    heat.title.set_fontsize(10)
    fig.colorbar(image, ax=heat, shrink=.8)
    schedule = fig.add_subplot(grid[1, :])
    for row, entry in enumerate(inspected['timeline']):
        schedule.broken_barh([(entry['model_start'], entry['length'])], (row - .35, .7),
                             facecolors='#267b87' if entry['accepted'] else '#ca7b58',
                             hatch=None if entry['accepted'] else '//')
        schedule.text(entry['model_start'] + entry['length'] / 2, row,
                      str(entry['requested_length']), ha='center', va='center', fontsize=8, color='white')
    schedule.set(xlim=(0, len(inspected['frames'])), ylim=(len(inspected['timeline']) - .3, -.7),
                 xlabel='Clip-local frame index (source IDs retained in inspection.json)',
                 ylabel='Attempted pass index', title=inspected['timeline_scope'])
    schedule.set_yticks(range(len(inspected['timeline'])))
    schedule.legend(handles=[Patch(facecolor='#267b87', label='Accepted'),
                             Patch(facecolor='#ca7b58', hatch='//', label='Rejected; still charged')],
                    loc='upper right', fontsize=8)
    fig.suptitle(f'{result.sequence_id} / {inspected["config_id"]}\n'
                 'Prediction diagnostic only: no RGB, ground truth, alignment or accuracy claim', fontsize=11)
    output.mkdir(parents=True, exist_ok=False)
    try:
        fig.savefig(output / 'tracks-and-schedule.png', dpi=160)
        fig.savefig(output / 'tracks-and-schedule.pdf', metadata={'CreationDate': None, 'ModDate': None})
    finally:
        plt.close(fig)
    receipt = {'inspection_version': 1, 'sequence_id': result.sequence_id, 'config_id': inspected['config_id'],
               'execution_policy': inspected['execution_policy'],
               'coordinate_frame': result.coordinate_frame, 'coordinates_scaled_or_aligned': False,
               'source_measured': result.costs.measured, 'held_out_or_accuracy_claim': False,
               'ground_truth_loaded': False, 'rgb_loaded': False, 'gpu_used': False,
               'selected_query_ids': [inspected['query_ids'][i] for i in inspected['selected_columns']],
               'query_selection': 'Lexicographically ordered IDs, evenly spaced; no error-based selection',
               'frame_ids': inspected['frames'], 'timeline': inspected['timeline'],
               'timeline_scope': inspected['timeline_scope'],
               'source_files': {name: file_hash(directory / name) for name in ('run.json', 'chunk_result.json', 'tracks.npz')},
               'renderer_sha256': file_hash(__file__), 'matplotlib_version': matplotlib.__version__,
               'files': {p.name: file_hash(p) for p in output.iterdir() if p.is_file()}}
    (output / 'inspection.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    return receipt
