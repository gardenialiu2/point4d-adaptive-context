"""CPU-only review of published summaries and explicitly synthetic fixtures.

No Point4D execution, model fitting, test prediction generation, or GT loading.
Run against the isolated reviewed checkout, not the working collector branch.
"""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--legacy-zip', type=Path, required=True)
    parser.add_argument('--collector-repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root / 'src'))
    from adaptive_point4d import policies, scheduler
    from adaptive_point4d.runner import run_policy_session

    def read(relative):
        return json.loads((root / relative).read_text())

    result = {
        'kind': 'vivian_scheduler_cpu_review_v1',
        'reviewed_revision': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'new_point4d_runs': 0,
        'new_model_fits': 0,
        'raw_predictions_recomputed': False,
        'metric_source': 'Published summary JSON only; raw runs not independently verified.',
        'aggregation': 'Equal-video mean EPE; sum candidate runtime / sum matching fixed48 runtime; diagnostic rows excluded.',
        'aggregate_rows': [],
        'synthetic_checks': {},
    }
    for group, relative in (
        ('test_prefix_1000_frames', 'results/test-2026-11-25/summary.json'),
        ('high_occlusion', 'results/occlusion-2026-11-26/summary.json'),
    ):
        rows = [r for r in read(relative)['rows'] if not r.get('diagnostic', False)]
        reference = {r['scene']: r for r in rows if r['model'] == 'fixed_48'}
        for name in ('linear', 'mlp', 'history_mlp', 'history_tree'):
            selected = [r for r in rows if r['model'] == name]
            assert {r['scene'] for r in selected} == set(reference)
            assert all(r['status'] == 'completed' for r in selected)
            assert all(r['n_valid'] == reference[r['scene']]['n_valid'] for r in selected)
            mean = float(np.mean([r['epe_m'] for r in selected]))
            base = float(np.mean([reference[r['scene']]['epe_m'] for r in selected]))
            runtime = sum(r['runtime_s'] for r in selected)
            reference_runtime = sum(reference[r['scene']]['runtime_s'] for r in selected)
            result['aggregate_rows'].append({
                'group': group, 'model': name, 'videos': len(selected),
                'mean_video_epe_m': mean, 'fixed48_mean_video_epe_m': base,
                'error_change_percent': 100 * (mean / base - 1),
                'runtime_ratio': runtime / reference_runtime,
                'video_error_wins': sum(r['epe_m'] < reference[r['scene']]['epe_m'] for r in selected),
                'max_peak_allocated_gib': max(r['peak_allocated_gib'] for r in selected),
                'fixed48_max_peak_allocated_gib': max(r['peak_allocated_gib'] for r in reference.values()),
                'eligible_at_1x_from_reported_runtime': runtime <= reference_runtime,
            })

    # Actual old model, synthetic decision features. Do not export its weights.
    with zipfile.ZipFile(args.legacy_zip) as archive:
        old_linear = json.loads(archive.read('scheduler-validation-grid/linear-lambda-0.01/scheduler.json'))
        old_tree = json.loads(archive.read('scheduler-validation-grid/history_tree-lambda-0.05/scheduler.json'))
    checks = result['synthetic_checks']
    probe = {'confidence_median': 70., 'confidence_lower_quantile': 60.,
             'low_confidence_fraction': 0., 'previous_chunks': []}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'old.json'
        path.write_text(json.dumps(old_linear))
        loaded = scheduler.load_scheduler(path)
        try:
            scheduler.choose_length(loaded, probe, 'linear')
        except ValueError as error:
            checks['old_model_version_collision'] = {
                'fixture': 'synthetic confidence row plus original supplied three-feature model',
                'loader_accepted_version': loaded['scheduler_version'],
                'expected_width': len(loaded['models']['linear']['x_scale']['mean']),
                'actual_width': scheduler.feature_matrix([probe], False).shape[1],
                'error': str(error),
            }
        else:
            raise AssertionError('Expected the reviewed version-collision regression')

    generator = np.random.default_rng(2883)
    changed = []
    changed_predictions = 0
    tree = scheduler.load_model(old_tree['models']['history_tree'])

    def confidence():
        median = float(generator.uniform(5, 160))
        return {'confidence_median': median,
                'confidence_lower_quantile': float(generator.uniform(1, median)),
                'low_confidence_fraction': 0.}

    names = ('confidence_median', 'confidence_lower_quantile', 'low_confidence_fraction')
    for index in range(100):
        row = confidence()
        row['previous_chunks'] = [dict(confidence(), chosen_length=48) for _ in range(2)]
        vector = [row[k] for k in names]
        for chunk in row['previous_chunks']:
            vector.extend([chunk[k] for k in names] + [chunk['chosen_length'] / 128., 1.])
        legacy_prediction = tree.predict(np.array([vector]))[0]
        changed_predictions += int(not np.array_equal(
            legacy_prediction, tree.predict(scheduler.feature_matrix([row], True))[0]))
        old_choice = scheduler.choose_from_prediction(
            legacy_prediction, scheduler.memory_vector(), old_tree['lambda_m_per_gib'])
        new_choice = scheduler.choose_length(old_tree, row, 'history_tree')
        if old_choice != new_choice:
            changed.append({'synthetic_case': index, 'legacy_choice': old_choice,
                            'six_feature_choice': new_choice})
    checks['old_tree_silent_layout_change'] = {
        'fixture': '100 synthetic confidence/history rows and original supplied tree',
        'cases_with_changed_prediction': changed_predictions,
        'cases_with_changed_choice': len(changed), 'first_difference': changed[:1],
    }

    # Exercise the actual runner's causal history using its analytic test session.
    spec = importlib.util.spec_from_file_location('review_learned_tests', root / 'tests/test_learned_direct.py')
    test_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = test_module
    spec.loader.exec_module(test_module)
    session = test_module.AnalyticSession(320)
    captured = []
    def capture(saved, row, model_name=None, menu=None):
        finished = session.calls
        expected = [r['end'] - r['start'] + 1 for r in finished[:-1]][-2:]
        assert [c['chosen_length'] for c in row['previous_chunks']] == expected
        length = finished[-1]['end'] - finished[-1]['start'] + 1
        assert np.isclose(row['confidence_median'], length + 25)
        assert np.isclose(row['median_speed_m'], .01)
        assert row['confidence_drop'] == 0.
        expected_overlap = 0. if len(finished) == 1 else abs(length - expected[-1]) / 100.
        assert np.isclose(row['overlap_disagreement_m'], expected_overlap)
        matrix = scheduler.feature_matrix([row], True)[0]
        assert matrix[[13, 21]].tolist() == ([0., 0.] if not expected else [0., 1.] if len(expected) == 1 else [1., 1.])
        captured.append({'history_lengths': expected, 'current_length': length})
        return (32, 64, 80)[(len(captured) - 1) % 3]
    policy_path = root / 'results/vivian-11-25/test-policies/linear-lambda-0/policy.json'
    # The policy stores a repo-relative path; use an absolute config copy.
    config = json.loads(policy_path.read_text())
    config['scheduler_path'] = str(root / config['scheduler_path'])
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'policy.json'
        path.write_text(json.dumps(config))
        with patch.object(policies, 'choose_length', side_effect=capture):
            run_policy_session(session, test_module._manifest(320), np.arange(100, 420),
                               'learned_direct', config_path=path)
    checks['causal_history_and_track_features'] = {
        'fixture': 'analytic CPU tracker; no Point4D/GT; varying executed lengths',
        'passed': True, 'decisions_checked': len(captured), 'examples': captured[:3],
    }

    # Existing canonicalization, isolated from the preparer's CLI/network work.
    source = args.collector_repo / 'scripts/prepare_scheduler_cohort.py'
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'family')
    namespace = {'re': re, 'TEST_SCENES': {}}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    result['occlusion_family_review'] = [
        {'sequence': r['sequence'], 'declared_family': r['family'],
         'collector_canonical_family': namespace['family'](r['sequence'])}
        for r in read('results/occlusion-2026-11-26/selection.json')['notes'] if r['status'] == 'prepared'
    ]

    spec = importlib.util.spec_from_file_location('review_occlusion', root / 'scripts/score_occlusion.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    visible = np.zeros((20, 5), dtype=bool)
    visible[:5, 0] = True
    visible[15:, 0] = True
    valid = np.ones_like(visible)
    scored = module.score_visibility(visible, valid)
    checks['occlusion_query_population'] = {
        'fixture': '20 synthetic frames; one initially visible point, four never-visible points',
        'all_point_median_occlusion_fraction': scored['median_occlusion_fraction'],
        'initially_visible_query_occlusion_fraction': float((~visible[:, 0]).mean()),
        'meaning': 'All-point rank does not measure occlusion of the actually registered queries.',
    }
    # Guard audit only: this does not fit or evaluate a model.
    rows = [dict(probe, split=split, sequence_id=name, scene_family_id='same-family')
            for split, name in [('train', 'view-a'), ('train', 'view-b'), ('val', 'view-c')]]
    train, val = scheduler._split_rows(rows)
    checks['trainer_family_guard'] = {
        'fixture': 'synthetic train/val rows with one shared family; no fit',
        'overlapping_family_accepted': bool(train and val),
        'actual_training_leakage_established': False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.out), 'aggregate_rows': len(result['aggregate_rows']),
                      'synthetic_checks': list(checks)}, indent=2))


if __name__ == '__main__':
    main()
