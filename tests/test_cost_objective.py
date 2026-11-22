"""Synthetic protocol checks only; no pilot/validation scores are selected here."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.cost_objective import (
    load_objective, select_validation_policy, timing_definition_hash,
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def make_payload(candidates=None):
    """Canonical schema example with invented measurements and artifact hashes.

    candidates maps config ID to (two per-video runtimes, two per-video EPEs).
    Real artifacts must later be checked by an audited source adapter.
    """
    candidates = candidates or {'candidate_a': ([10., 20.], [.4, .4])}
    hardware = {'gpu_name': 'SYNTHETIC GPU', 'gpu_uuid': 'SYNTHETIC-ID',
                'gpu_total_memory_bytes': 10000, 'torch_version': 'synthetic',
                'cuda_version': 'synthetic', 'precision': 'synthetic'}
    runner = digest('same-policy-runner')
    execution = {'source_revision': 'a' * 40, 'checkpoint_sha256': digest('backbone'),
                 'runner_source_sha256': runner, 'callback_signature': digest('raw-and-event-callbacks'),
                 'timing_definition_sha256': timing_definition_hash(),
                 'warmup_protocol_sha256': digest('same-declared-warmup'),
                 'scoring_protocol_sha256': digest('frozen-video-EPE-protocol')}
    configs = [{'config_id': 'fixed_48', 'policy_name': 'fixed_48',
                'config_sha256': digest('fixed48-config-including-seed0'), 'decision_timing': 'direct'}]
    configs += [{'config_id': name, 'policy_name': name, 'config_sha256': digest(name + '-config-seed0'),
                 'decision_timing': 'direct'} for name in candidates]
    cohort = [{'sequence_id': 'val-video-' + str(index), 'scene_family_id': 'independent-family-' + str(index),
               'input_signature': digest('input-' + str(index)),
               'evaluation_signature': digest('annotations-and-protocol-' + str(index))} for index in (0, 1)]
    payload = {'schema_version': 1, 'kind': 'canonical_validation_records_v1',
               'reference_config_id': 'fixed_48', 'runner_source_sha256': runner,
               'execution_provenance': execution, 'repeat_seeds': [0, 0, 0],
               'hardware': hardware, 'configs': configs, 'cohort': cohort, 'records': []}
    plans = {'fixed_48': ([10., 20.], [.5, .5]), **candidates}
    for config in configs:
        times, epes = plans[config['config_id']]
        for index, video in enumerate(cohort):
            for repeat in range(3):
                identity = f'{config["config_id"]}-{video["sequence_id"]}-{repeat}'
                payload['records'].append({**copy.deepcopy(video), 'config_id': config['config_id'],
                    'config_sha256': config['config_sha256'], 'decision_timing': config['decision_timing'],
                    'repeat_id': repeat, 'seed': 0, 'measurement_phase': 'measurement',
                    'split': 'val', 'status': 'completed', 'measured': True,
                    'runtime_scope': 'full_policy_execution_wall', 'runtime_s': times[index],
                    'epe_scope': 'video_mean_epe_m', 'epe_m': epes[index],
                    'n_scored_valid_observations': 100, 'n_missing_predictions': 0,
                    'n_nonfinite_predictions': 0,
                    'peak_allocated_bytes': 1000, 'peak_reserved_bytes': 2000,
                    'hardware': copy.deepcopy(hardware),
                    'provenance': {'run_path': f'validation/{identity}/run.json', 'run_sha256': digest(identity + '-run'),
                        'score_path': f'validation/{identity}/score.json', 'score_sha256': digest(identity + '-score'),
                        'runner_source_sha256': runner, 'execution_provenance': copy.deepcopy(execution)}})
    return payload


def rows(payload, name, sequence=None):
    return [r for r in payload['records'] if r['config_id'] == name
            and (sequence is None or r['sequence_id'] == sequence)]


def mark_oom(row):
    row.update(status='oom', failure_reason='synthetic GPU OOM', runtime_s=None, epe_m=None,
               peak_allocated_bytes=None, peak_reserved_bytes=None)
    row['provenance'].update(score_path=None, score_sha256=None)


class CostObjectiveTest(unittest.TestCase):
    def test_predeclared_budgets_and_exact_boundary(self):
        payload = make_payload({'at_primary': ([10., 20.], [.4, .4]),
                                'at_125': ([12.5, 25.], [.3, .3]),
                                'at_150': ([15., 30.], [.2, .2]),
                                'over_150': ([15., 30.00001], [.1, .1])})
        result = select_validation_policy(payload)
        self.assertEqual([s['chosen_config_id'] for s in result['selections']], ['at_primary', 'at_125', 'at_150'])
        self.assertEqual([s['runtime_ratio'] for s in result['selections']], [1., 1.25, 1.5])
        self.assertNotIn('over_150', result['selections'][-1]['eligible_config_ids'])
        self.assertFalse(result['peak_memory_penalty_used'])
        self.assertTrue(result['validation_only'])
        self.assertFalse(result['source_artifacts_read'])
        self.assertIn('future audited adapter', result['integration_limit'])
        for choice in result['selections']:
            selected = result['config_summaries'][choice['chosen_config_id']]
            self.assertEqual(choice['chosen_config_sha256'], selected['config_sha256'])

    def test_runtime_uses_per_video_medians_then_ratio_of_sums(self):
        payload = make_payload({'candidate_a': ([2., 99.], [.1, .1])})
        for row in rows(payload, 'fixed_48', 'val-video-0'):
            row['runtime_s'] = [1., 1000., 1.][row['repeat_id']]
        for row in rows(payload, 'fixed_48', 'val-video-1'):
            row['runtime_s'] = [100., 9999., 100.][row['repeat_id']]
        result = select_validation_policy(payload)
        self.assertEqual(result['reference_total_median_runtime_s'], 101.)
        # Mean per-video ratios would exceed 1; ratio of sums is exactly 1.
        self.assertEqual(result['selections'][0]['chosen_config_id'], 'candidate_a')
        self.assertEqual(result['selections'][0]['observed_runtime_ratio'], 1.)

    def test_epe_means_repetitions_then_equal_weight_videos(self):
        payload = make_payload({'candidate_a': ([10., 20.], [0., 0.]),
                                'candidate_b': ([10., 20.], [.4, .4])})
        for row in rows(payload, 'candidate_a'):
            row['epe_m'] = [0., 0., 1.5][row['repeat_id']]
            row['n_valid_points'] = 100000 if row['sequence_id'].endswith('0') else 1
        result = select_validation_policy(payload)
        self.assertEqual(result['config_summaries']['candidate_a']['mean_video_epe_m'], .5)
        self.assertEqual(result['selections'][0]['chosen_config_id'], 'candidate_b')
        for row in rows(payload, 'candidate_a'):
            row['epe_m'] = 0. if row['sequence_id'].endswith('0') else .6
        result = select_validation_policy(payload)
        self.assertAlmostEqual(result['config_summaries']['candidate_a']['mean_video_epe_m'], .3)
        self.assertEqual(result['selections'][0]['chosen_config_id'], 'candidate_a')

    def test_quality_ties_use_faster_then_stable_id_and_ignore_peak_reward(self):
        payload = make_payload({'z_fast': ([9., 20.], [.4, .4]),
                                'a_fast': ([9., 20.], [.4, .4]),
                                'slower_tiny_memory': ([10., 20.], [.4, .4])})
        for row in rows(payload, 'slower_tiny_memory'):
            row.update(peak_allocated_bytes=1, peak_reserved_bytes=2)
        result = select_validation_policy(payload)
        self.assertTrue(all(s['chosen_config_id'] == 'a_fast' for s in result['selections']))

    def test_one_oom_or_invalid_measurement_makes_whole_candidate_infeasible(self):
        payload = make_payload()
        mark_oom(rows(payload, 'candidate_a')[0])
        result = select_validation_policy(payload)
        self.assertFalse(result['config_summaries']['candidate_a']['feasible'])
        self.assertIsNone(result['config_summaries']['candidate_a']['mean_video_epe_m'])
        self.assertEqual(len(result['config_summaries']['candidate_a']['infeasibility_reasons']), 1)
        self.assertTrue(all(s['reference_fallback_selected'] for s in result['selections']))
        for bad in [None, -1.]:
            current = make_payload()
            rows(current, 'candidate_a')[0]['epe_m'] = bad
            receipt = select_validation_policy(current)
            self.assertFalse(receipt['config_summaries']['candidate_a']['feasible'])
        current = make_payload()
        rows(current, 'candidate_a')[0]['peak_reserved_bytes'] = 10001
        self.assertFalse(select_validation_policy(current)['config_summaries']['candidate_a']['feasible'])

    def test_invalid_reference_is_fatal(self):
        payload = make_payload()
        mark_oom(rows(payload, 'fixed_48')[0])
        with self.assertRaisesRegex(ValueError, 'Invalid fixed48 reference'):
            select_validation_policy(payload)

    def test_incomplete_prediction_coverage_cannot_win_on_low_finite_epe(self):
        for field, value in [('n_scored_valid_observations', 0),
                             ('n_missing_predictions', 1), ('n_nonfinite_predictions', 1)]:
            payload = make_payload()
            rows(payload, 'candidate_a')[0][field] = value
            result = select_validation_policy(payload)
            self.assertFalse(result['config_summaries']['candidate_a']['feasible'])
            self.assertTrue(result['selections'][0]['reference_fallback_selected'])
        payload = make_payload()
        rows(payload, 'fixed_48')[0]['n_missing_predictions'] = 1
        with self.assertRaisesRegex(ValueError, 'Invalid fixed48 reference'):
            select_validation_policy(payload)
        payload = make_payload()
        rows(payload, 'candidate_a')[0]['n_scored_valid_observations'] = 99
        with self.assertRaisesRegex(ValueError, 'reference cohort'):
            select_validation_policy(payload)

    def test_nonfinite_aggregate_is_not_selected_or_serialized(self):
        payload = make_payload()
        for row in rows(payload, 'fixed_48'):
            row['runtime_s'] = 1e308
        with self.assertRaisesRegex(ValueError, 'Invalid fixed48 reference'):
            select_validation_policy(payload)

    def test_train_test_and_inspected_pilot_families_are_rejected(self):
        for split in ('train', 'test', 'mixed', 'validation'):
            payload = make_payload()
            payload['records'][0]['split'] = split
            with self.assertRaisesRegex(ValueError, 'Only validation'):
                select_validation_policy(payload)
        for family in ('pointodyssey-r4_new_f', 'pointodyssey-scene_d78_0318_3rd', 'r4_new_f-variant'):
            payload = make_payload()
            payload['cohort'][0]['scene_family_id'] = family
            with self.assertRaisesRegex(ValueError, 'development pilot'):
                select_validation_policy(payload)

    def test_incomplete_duplicate_or_mismatched_grids_are_rejected(self):
        payload = make_payload()
        payload['records'].pop()
        with self.assertRaisesRegex(ValueError, 'Missing'):
            select_validation_policy(payload)
        payload = make_payload()
        payload['records'].append(copy.deepcopy(payload['records'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate configuration'):
            select_validation_policy(payload)
        payload = make_payload()
        payload['records'][1]['provenance'] = copy.deepcopy(payload['records'][0]['provenance'])
        with self.assertRaisesRegex(ValueError, 'reused source run artifact'):
            select_validation_policy(payload)
        for field in ('input_signature', 'evaluation_signature', 'scene_family_id'):
            payload = make_payload()
            rows(payload, 'candidate_a')[0][field] = digest('different')
            with self.assertRaisesRegex(ValueError, 'reference cohort'):
                select_validation_policy(payload)

    def test_old_scope_unmeasured_warmup_seed_and_hardware_mismatch_rejected(self):
        cases = [('runtime_scope', 'upstream_tracking_only', 'Runtime scope'),
                 ('measured', False, 'Unmeasured'),
                 ('measurement_phase', 'warmup', 'Warmup'),
                 ('seed', 7, 'seeds'),
                 ('decision_timing', 'inspect_and_retry', 'decision timing')]
        for field, value, message in cases:
            payload = make_payload()
            rows(payload, 'candidate_a')[0][field] = value
            with self.assertRaisesRegex(ValueError, message):
                select_validation_policy(payload)
        payload = make_payload()
        rows(payload, 'candidate_a')[0]['hardware']['gpu_uuid'] = 'different-device'
        with self.assertRaisesRegex(ValueError, 'Hardware'):
            select_validation_policy(payload)

    def test_immutable_configs_and_execution_provenance_must_match(self):
        payload = make_payload()
        rows(payload, 'candidate_a')[0]['config_sha256'] = digest('changed-threshold')
        with self.assertRaisesRegex(ValueError, 'configuration hash'):
            select_validation_policy(payload)
        for field in ('checkpoint_sha256', 'source_revision', 'callback_signature',
                      'timing_definition_sha256', 'warmup_protocol_sha256', 'scoring_protocol_sha256'):
            payload = make_payload()
            rows(payload, 'candidate_a')[0]['provenance']['execution_provenance'][field] = digest('different')
            with self.assertRaisesRegex(ValueError, 'provenance differs'):
                select_validation_policy(payload)
        payload = make_payload()
        del payload['records'][0]['provenance']['run_sha256']
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            select_validation_policy(payload)

    def test_objective_cannot_change_budgets_after_observation(self):
        objective = load_objective()
        objective['budgets'][0]['runtime_ratio'] = 1.01
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            select_validation_policy(make_payload(), objective=objective)

    def test_cli_receipt_failure_and_overwrite_refusal(self):
        spec = importlib.util.spec_from_file_location('validation_selector_cli', ROOT / 'scripts/select_validation_policy.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, output = folder / 'synthetic.json', folder / 'selection.json'
            source.write_text(json.dumps(make_payload()))
            args = ['--records', str(source), '--output', str(output)]
            with redirect_stdout(io.StringIO()):
                cli.main(args)
            before = output.read_bytes()
            receipt = json.loads(before)
            self.assertEqual(receipt['records_file_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                cli.main(args)
            self.assertEqual(output.read_bytes(), before)
            payload = make_payload()
            payload['records'][0]['split'] = 'test'
            source.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                cli.main(['--records', str(source), '--output', str(folder / 'failure.json')])
            self.assertEqual(json.loads((folder / 'failure.json').read_text())['status'], 'failed')

    def test_runner_exports_explicit_wall_scope_without_changing_inference(self):
        fixtures = runpy.run_path(str(ROOT / 'tests/test_policy_execution.py'))
        from adaptive_point4d.runner import run_policy_session
        import numpy as np
        result = run_policy_session(fixtures['FakeSession'](120), fixtures['manifest'](120),
                                    np.arange(120), 'fixed_48')
        self.assertEqual(result.costs['runtime_scope'], 'full_policy_execution_wall')
        self.assertEqual(result.result.optional_signals['policy_execution']['runtime_scope'],
                         'full_policy_execution_wall')
        self.assertEqual(result.costs['n_passes'], 3)


if __name__ == '__main__':
    unittest.main()
