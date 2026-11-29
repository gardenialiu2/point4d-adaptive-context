"""Conservative family aliases and annotation-only ranking of frozen queries."""
import re
import numpy as np
from adaptive_point4d.pointodyssey import longest_occlusion


def canonical_family(name):
    name = re.sub(r'^pointodyssey[-_]', '', name).replace('-', '_')
    match = re.match(r'^(?:ani(?:mal)?)(\d+)(?:_|$)', name)
    if match: return 'animal' + match[1]
    match = re.match(r'^(?:character|robot|r)(\d+)(?:_|$)', name)
    if match: return 'robot' + match[1]
    if name.startswith('scene_d78'): return 'scene_d78'
    if name.startswith('dancingroom'): return 'dancingroom'
    if name.startswith('scene_recording_20210910_S05_S06'): return 'scene_recording_20210910_S05_S06'
    if name in ('kg_ego1','kg_ego2','kg'): return 'kg'
    return re.sub(r'_(?:ego\d*|3rd\d*|egocentric)$', '', name)


def rank_frozen_queries(manifest, truth, *, min_valid=8):
    if (manifest.sequence_id != truth.sequence_id or manifest.coordinate_frame != truth.coordinate_frame
            or manifest.frame_ids != truth.frame_ids or [q.query_id for q in manifest.queries] != truth.query_ids):
        raise ValueError('ranking requires exactly the evaluation frame/query identities')
    if manifest.sampling_stride != 1 or len(manifest.queries) != 32:
        raise ValueError('ranking requires 32 frozen queries at stride1')
    if (not truth.valid[0].all() or not truth.visibility[0].all()
            or not np.isfinite(truth.trajectories[truth.valid]).all()):
        raise ValueError('queries must be initially valid/visible and valid coordinates finite')
    counts = truth.valid.sum(axis=0)
    if (counts < min_valid).any():
        raise ValueError('a frozen query has fewer than eight valid frames; do not silently drop it')
    fractions = (truth.valid & ~truth.visibility).sum(axis=0) / counts
    longest = [longest_occlusion(truth.visibility[:, c], truth.valid[:, c]) for c in range(32)]
    return {'sequence_id': manifest.sequence_id, 'family': canonical_family(manifest.sequence_id),
            'frame_count': len(manifest.frame_ids), 'first_frame': manifest.frame_ids[0],
            'last_frame': manifest.frame_ids[-1], 'query_ids': truth.query_ids,
            'median_occlusion_fraction': float(np.median(fractions)),
            'median_longest_occlusion_frames': float(np.median(longest)),
            'per_query_valid_frames': counts.astype(int).tolist(),
            'per_query_hidden_fraction': fractions.tolist(), 'per_query_longest_run': longest,
            'annotation_only': True, 'tracking_scores_used': False,
            'metric_definition': 'valid & hidden / valid; invalid breaks longest hidden run; min_valid=8',
            'definition_status': 'matches pinned quantities; requires Vivian versioned contract before collection'}


def rank_key(row):
    return (-row['median_occlusion_fraction'], -row['median_longest_occlusion_frames'], row['sequence_id'])
