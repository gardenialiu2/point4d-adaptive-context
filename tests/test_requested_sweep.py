from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from test_policy_execution import FakeSession, manifest
from adaptive_point4d.runner import run_policy_session
from adaptive_point4d.measurement_provenance import load_measurement_protocol

ROOT=Path(__file__).resolve().parents[1]


class RequestedSweepTest(unittest.TestCase):
    def test_all36_pushed_model_configs_finish_without_missing_feature_fill(self):
        m=replace(manifest(400),manifest_version='0.3',lengths=[32,48,64,80,96,128])
        menu=json.loads((ROOT/'results/vivian-redesign-2026-11-29-no-r0/rollout_menu.json').read_text())
        self.assertEqual(len(menu),36)
        with tempfile.TemporaryDirectory() as d:
            for i,item in enumerate(menu):
                with self.subTest(model=item['model_name'],cost=item['cost'],penalty=item['penalty']):
                    config={**item,'scheduler_path':str(ROOT/item['scheduler_file']),'lengths':m.lengths,
                            'low_confidence_threshold':.5,'lower_quantile':.25,'threshold_tuned':False}
                    p=Path(d)/f'{i}.json';p.write_text(json.dumps(config))
                    session=FakeSession(400,confidence={n:.5 for n in m.lengths})
                    run=run_policy_session(session,m,np.arange(400),'learned_direct',config_path=p)
                    self.assertEqual([c[1] for c in session.calls[:4]],[48]*4)
                    self.assertEqual(run.result.frame_ids,list(range(400)))
                    self.assertFalse(run.costs['measured'])
                    for event in run.decisions[:4]:
                        self.assertEqual(event['decision']['reason'],'strict_six_feature_bootstrap_four_fixed48_chunks')

    def test_fixed64_has_shared_initial48_under_six_length_contract(self):
        m=replace(manifest(400),manifest_version='0.3',lengths=[32,48,64,80,96,128])
        session=FakeSession(400)
        run_policy_session(session,m,np.arange(400),'fixed_64')
        self.assertEqual([c[1] for c in session.calls[:3]],[48,64,64])

    def test_frozen_job_count_and_shared_baseline_count(self):
        path=ROOT/'configs/requested-validation-single-pass/declaration.json'
        x=json.loads(path.read_text())
        self.assertEqual(len(x['configs']),38)
        self.assertEqual(len(x['jobs']),76)
        self.assertEqual(sum(j['policy'].startswith('fixed_') for j in x['jobs']),4)
        self.assertEqual(len({j['job_id'] for j in x['jobs']}),76)
        self.assertEqual(x['warmup_runs'],0)
        self.assertEqual(x['total_full_video_runs'],76)
        self.assertEqual({j['repeat_id'] for j in x['jobs']},{0})
        self.assertTrue(x['human_selection_only'])

    def test_single_pass_protocol_is_explicit_and_legacy_is_preserved(self):
        single=load_measurement_protocol(ROOT/'configs/policy_single_pass_screen.json')
        self.assertEqual(single['repeat_seeds'],[0])
        self.assertEqual(single['warmup_runs'],0)
        legacy=load_measurement_protocol(ROOT/'configs/policy_measurement_protocol.json')
        self.assertEqual(len(legacy['repeat_seeds']),3)
        legacy['warmup_runs']=0
        with self.assertRaises(ValueError):load_measurement_protocol(legacy)
