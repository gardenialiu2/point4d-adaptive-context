"""The parallel plan changes assignment, not the scientific job grid."""
from collections import Counter
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


class ParallelValidationPlanTest(unittest.TestCase):
    def test_video_shards_keep_same_gpu_references_without_extra_runs(self):
        single=json.loads((ROOT/'configs/requested-validation-single-pass/declaration.json').read_text())
        parallel=json.loads((ROOT/'configs/requested-validation-parallel/declaration.json').read_text())
        execution=parallel['parallel_execution']
        self.assertTrue(execution['enabled'])
        self.assertEqual(execution['gpu_count'],2)
        self.assertEqual(execution['max_active_jobs_per_gpu'],1)
        self.assertEqual(execution['video_assignment'],{'ani1_new_f':0,'ani16_new_':1})
        self.assertEqual(parallel['measured_runs'],76)
        self.assertEqual(parallel['warmup_runs'],0)
        self.assertEqual(parallel['total_full_video_runs'],76)
        self.assertEqual(Counter(j['gpu_index'] for j in parallel['jobs']),{0:38,1:38})
        self.assertEqual({j['job_id'] for j in parallel['jobs']},{j['job_id'] for j in single['jobs']})
        self.assertEqual(parallel['models_sha256'],single['models_sha256'])
        self.assertEqual(parallel['menu_sha256'],single['menu_sha256'])
        self.assertEqual(parallel['measurement_protocol'],single['measurement_protocol'])
        for sequence,gpu_index in execution['video_assignment'].items():
            jobs=[j for j in parallel['jobs'] if j['sequence_id']==sequence]
            self.assertEqual({j['gpu_index'] for j in jobs},{gpu_index})
            self.assertEqual([j['policy'] for j in jobs[:2]],['fixed_48','fixed_64'])
            self.assertEqual(sum(j['policy'].startswith('fixed_') for j in jobs),2)
            self.assertTrue(all(j['repeat_id']==0 for j in jobs))
        self.assertTrue(parallel['human_selection_only'])
        self.assertIsNone(parallel['automatic_runtime_cutoff'])
