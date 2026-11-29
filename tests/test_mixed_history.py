"""Synthetic CPU checks. No GPU timing/accuracy is asserted or measured."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
import tempfile
import json
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.contracts import SIX_WAY_LENGTHS, QuerySpec
from adaptive_point4d.mixed_history import declare_history, branch_calls
from adaptive_point4d.triple_runner import collect_triple
from adaptive_point4d.paired_runner import _snapshot_fingerprint

spec = importlib.util.spec_from_file_location('mixed_doubles', ROOT/'tests/test_paired_runner.py')
fakes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fakes)


def manifest(frames=1000):
    return replace(fakes.make_manifest(frames, 1000), manifest_version='0.3', lengths=list(SIX_WAY_LENGTHS))


class MixedHistoryTest(unittest.TestCase):
    def test_target_schedule_is_same_history_and_deduplicates(self):
        for policy in ('fixed32', 'fixed64', 'seeded'):
            a = declare_history('training', 1000, policy)
            b = declare_history('training', 1000, policy, targets=(200, 200, 400, 600, 800))
            self.assertEqual(a['actual_length_sequence'], b['actual_length_sequence'])
            self.assertEqual(len(a['jobs']), 4)
            self.assertEqual(len(b['jobs']), 4)
            self.assertEqual(b['ineligible_targets'][0]['reason'], 'duplicate_achieved_state')
            for job in a['jobs']:
                prefix = job['prefix_lengths']
                self.assertEqual(prefix, a['actual_length_sequence'][:len(prefix)])
                self.assertGreaterEqual(job['first_unprocessed_model_index'], job['target'])
                self.assertGreaterEqual(len(prefix), 3)
                previous = 48 + sum(n-8 for n in prefix[1:-1])
                self.assertTrue(len(prefix) == 3 or previous < job['target'])

    def test_actual_six_branches_match_declaration_and_order_does_not_matter(self):
        m = manifest()
        plan = declare_history(m.sequence_id, 1000, 'seeded')['jobs'][0]
        a = collect_triple(fakes.FakeSession(1000), m, m.frame_ids, prefix_lengths=plan['prefix_lengths'])
        b = collect_triple(fakes.FakeSession(1000), m, m.frame_ids, prefix_lengths=plan['prefix_lengths'],
                           branch_order=tuple(reversed(SIX_WAY_LENGTHS)))
        self.assertEqual(a.prefix.end_frame, plan['model_prefix_end'])
        self.assertEqual(a.triple.scoring_frame_ids, m.frame_ids[a.prefix.end_frame+1:])
        self.assertEqual(a.history['prefix_lengths'], plan['prefix_lengths'])
        self.assertEqual([x['length'] for x in a.history['accepted_history_newest_first']],
                         list(reversed(plan['prefix_lengths'][-3:])))
        for n, branch in a.triple.branches.items():
            self.assertEqual(branch.input_state_id, a.prefix.state_id)
            np.testing.assert_array_equal(branch.trajectories_global, b.triple.branches[n].trajectories_global)
            self.assertFalse(np.shares_memory(branch.trajectories_global, a.prefix.traj))
            self.assertFalse(np.shares_memory(a.final_snapshots[n].traj, a.prefix.traj))
            actual = a.final_snapshots[n].passes[a.branch_pass_start:]
            planned = plan['branch_calls'][str(n)]
            self.assertEqual([(p.start,p.end,p.length) for p in actual],
                             [(p['start'],p['end'],p['length']) for p in planned])
            self.assertEqual(actual[-1].end, 999)
            for old, new in zip(actual, actual[1:]): self.assertEqual(new.start, old.end-7)
            self.assertFalse(branch.costs.measured)

    def test_isolation_mutations_rejected_and_state_freeze_precedes_branches(self):
        m = manifest(400)
        seen = []
        class Mutator(fakes.FakeSession):
            def advance(self, incoming, length):
                if len(incoming.passes) == 3: incoming.conf[0,0] += .1
                return super().advance(incoming, length)
        with self.assertRaisesRegex(RuntimeError, 'mutated'):
            collect_triple(Mutator(400), m, m.frame_ids, prefix_lengths=[48,32,64])
        session = fakes.FakeSession(400)
        def frozen(prefix, history):
            seen.append(prefix.state_id)
            self.assertEqual(len(session.calls), 2)  # only accepted prefix, no candidate yet
            self.assertEqual(_snapshot_fingerprint(prefix), history['state_fingerprint_before_branching'])
        collect_triple(session, m, m.frame_ids, prefix_lengths=[48,32,64], on_prefix=frozen)
        self.assertEqual(len(seen), 1)

    def test_terminal_candidate_rejected_and_final_continuation_can_truncate(self):
        m = manifest(200)
        session = fakes.FakeSession(200)
        with self.assertRaisesRegex(ValueError, 'full'):
            collect_triple(session, m, m.frame_ids, prefix_lengths=[48,64,64])
        self.assertEqual(session.calls, [])
        windows = branch_calls(200, 1000)
        self.assertTrue(any(x[-1]['terminal'] for x in windows.values()))
        self.assertEqual(declare_history('short', 200, 'fixed64')['jobs'], [])

    def test_source_offsets_and_strides_and_scoring_overlap(self):
        m = manifest(400)
        a = collect_triple(fakes.FakeSession(400), m, m.frame_ids, prefix_lengths=[48,32,64])
        self.assertEqual(a.history['accepted_history_newest_first'][0]['source_end'], 1127)
        with self.assertRaises(ValueError):
            collect_triple(fakes.FakeSession(400), replace(m, sampling_stride=2, frame_ids=list(range(0,800,2))),
                           list(range(0,800,2)), prefix_lengths=[48,32,64])
        with self.assertRaisesRegex(ValueError, 'all-new'):
            collect_triple(fakes.FakeSession(400), m, m.frame_ids, prefix_lengths=[48,32,64],
                           scoring_frame_ids=m.frame_ids[120:])

    def test_missing_history_is_explicit_and_no_feature_zero_fill(self):
        m = manifest(400)
        a = collect_triple(fakes.FakeSession(400), m, m.frame_ids)
        self.assertEqual([x['present'] for x in a.history['accepted_history_newest_first']], [True,False,False])
        self.assertIsNone(a.history['accepted_history_newest_first'][1]['length'])
        self.assertIn('unextracted', a.history['feature_status'])

    def test_raw_prefix_pass_mutation_is_detected(self):
        m=manifest(400)
        class RawMutator(fakes.FakeSession):
            def advance(self,incoming,length):
                if len(incoming.passes)==3:
                    incoming.passes[0].confidence[0,0]+=.1
                return super().advance(incoming,length)
        with self.assertRaisesRegex(RuntimeError,'mutated'):
            collect_triple(RawMutator(400),m,m.frame_ids,prefix_lengths=[48,32,64])

    def test_cli_dry_run_all_new_and_real_inference_requires_launch_receipt(self):
        module=importlib.util.spec_from_file_location('mixed_cli',ROOT/'scripts/collect_triples.py')
        cli=importlib.util.module_from_spec(module);module.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);images=folder/'images';images.mkdir()
            for i in range(400):cv2.imwrite(str(images/f'{i:04d}.png'),np.zeros((4,6,3),np.uint8))
            runner={'schema_version':1,'sequence_id':'actual-clip','input':'images','max_frames':400,
                    'frame_step':1,'start_frame':0,'image_hw':[4,6],
                    'queries':{'type':'explicit','uv':[[1.,1.],[3.,2.]],'ids':['id-b','id-a']}}
            m=replace(manifest(400),frame_ids=list(range(400)),input_height=4,input_width=6,
                      queries=[QuerySpec('id-b',(1.,1.),'person'),QuerySpec('id-a',(3.,2.),'person')])
            (folder/'runner.json').write_text(json.dumps(runner));(folder/'sequence.json').write_text(json.dumps(m.to_dict()))
            (folder/'job.json').write_text(json.dumps({'prefix_lengths':[48,32,64],'model_endpoint':399}))
            args=['--manifest',str(folder/'runner.json'),'--sequence-manifest',str(folder/'sequence.json'),
                  '--prefix-plan',str(folder/'job.json'),'--output',str(folder/'dry')]
            cli.main(args+['--dry-run'])
            record=json.loads((folder/'dry/run.json').read_text())
            self.assertEqual(record['scoring_frame_ids'],list(range(128,400)))
            self.assertEqual(record['prefix_lengths'],[48,32,64])
            args[-1]=str(folder/'real-refused')
            with self.assertRaisesRegex(ValueError,'launch-receipt'):cli.main(args)
            refused=json.loads((folder/'real-refused/run.json').read_text())
            self.assertEqual(refused['status'],'failed');self.assertNotIn('hardware',refused)


if __name__ == '__main__': unittest.main()
