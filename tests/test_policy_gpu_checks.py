"""Bounded GPU verification control flow, tested without CUDA or real data."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SPEC = importlib.util.spec_from_file_location('verify_policy_gpu', ROOT / 'scripts/verify_policy_gpu.py')
CHECKS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CHECKS
SPEC.loader.exec_module(CHECKS)
from adaptive_point4d.contracts import QuerySpec, SequenceManifest


@dataclass(frozen=True)
class Pass:
    start: int
    end: int
    length: int
    terminal: bool
    traj_global: np.ndarray
    pred_local: np.ndarray
    confidence: np.ndarray
    costs: dict


@dataclass(frozen=True)
class Snapshot:
    state_id: str
    start_frame: int
    end_frame: int
    committed_until: int
    traj: np.ndarray
    conf: np.ndarray
    passes: tuple


class FakeSession:
    def __init__(self, count=120):
        self.frame_count = count
        self.query_count = 2

    def initial(self, length=48):
        return self.advance(None, length)

    def advance(self, incoming, length):
        start = 0 if incoming is None else incoming.end_frame - 7
        end = min(start + length, self.frame_count) - 1
        span = end - start + 1
        raw = np.zeros((span, 2, 3), dtype=np.float32)
        raw[:, :, 0] = np.arange(start, end + 1)[:, None] / 100
        raw[:, :, 1] = span / 100
        confidence = np.full((span, 2), 25 + span, dtype=np.float32)
        traj = np.zeros((end + 1, 2, 3), dtype=np.float32)
        conf = np.zeros((end + 1, 2), dtype=np.float32)
        if incoming is not None:
            traj[:len(incoming.traj)] = incoming.traj
            conf[:len(incoming.conf)] = incoming.conf
        traj[start:] = raw
        conf[start:] = confidence
        for array in (raw, confidence, traj, conf):
            array.setflags(write=False)
        chunk = Pass(start, end, span, span < length, raw, raw, confidence,
                     {'runtime_s': 1.0, 'peak_cuda_allocated_bytes': 2**20,
                      'peak_cuda_reserved_bytes': 2**21, 'measured': False, 'n_passes': 1})
        prefix = () if incoming is None else incoming.passes
        return Snapshot(('initial' if incoming is None else incoming.state_id) + f'/{length}', start,
                        end, end if end == self.frame_count - 1 else end - 8,
                        traj, conf, prefix + (chunk,))


def inputs(count=120, queries=2, version='0.1'):
    ids = np.asarray(['point-0', 'point-1'])
    uv = np.asarray([[1, 1], [3, 2]], dtype=np.float32)
    source = np.arange(700, 700 + count)
    manifest = SequenceManifest(version, 'cpu-test', 'scene', 'val', 'short_occlusion',
                                'synthetic_fixture', source.tolist(), 1, 4, 6,
                                [QuerySpec(str(i), tuple(p), 'object') for i, p in zip(ids, uv)],
                                '/must/not/open/ground-truth.json', 'frame0_camera', 8,
                                [32, 48, 64] if version == '0.2' else [48, 64])
    return CHECKS.VerificationInputs(np.zeros((count, 4, 6, 3), dtype=np.uint8), uv, ids, source,
                                    manifest, {'processed_images_sha256': 'images',
                                               'query_uv_sha256': 'uv', 'query_ids_sha256': 'ids'})


HARDWARE = {'checkpoint_sha256': 'weights', 'upstream_commit': 'pinned',
            'torch_version': 'unit', 'cuda_version': 'none', 'precision': 'fake'}


def reference(model, data, length):
    session = FakeSession(len(data.images))
    state = session.initial(length)
    while state.end_frame < session.frame_count - 1:
        state = session.advance(state, length)
    return state.traj, state.conf, {'tracking_seconds': len(state.passes)}


def run_harness(output, *, data=None, session_factory=None, ref=reference, **kwargs):
    return CHECKS.verify_policy_run(output, input_loader=lambda: data or inputs(),
                                    model_loader=lambda: (object(), HARDWARE), reference_runner=ref,
                                    session_factory=session_factory or (lambda model, data: FakeSession()),
                                    require_real=False, **kwargs)


class PolicyGPUChecks(unittest.TestCase):
    def test_complete_harness_loads_once_and_charges_extensions(self):
        loaded, sessions, lengths = [], [], []
        with tempfile.TemporaryDirectory() as temp:
            def load():
                loaded.append(1)
                return object(), HARDWARE
            def make(model, data):
                session = FakeSession()
                sessions.append(session)
                return session
            def upstream(model, data, length):
                lengths.append(length)
                return reference(model, data, length)
            output = Path(temp) / 'verification'
            result = CHECKS.verify_policy_run(output, input_loader=inputs, model_loader=load,
                                              reference_runner=upstream, session_factory=make,
                                              require_real=False)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(sessions), 4)
            self.assertEqual(len({id(x) for x in sessions}), 4)
            self.assertEqual(lengths, [48, 64])
            self.assertEqual(len(result['checks']), 9)
            self.assertFalse(result['real_gpu_verification'])
            case = result['case_records']['verification_extend']
            self.assertEqual(case['costs']['n_passes'], 4)
            self.assertEqual(case['costs']['n_rejected_passes'], 2)
            self.assertTrue(all(x['unchanged'] for x in case['snapshot_audits']))
            self.assertTrue((output / 'verification_extend/passes/pass-0000.npz').is_file())
            raw_meta = json.loads((output / 'verification_extend/passes/pass-0000.json').read_text())
            self.assertFalse(raw_meta['accepted'])
            self.assertFalse(result['tolerance']['automatic_relaxation'])
            self.assertEqual(result['tolerance']['rtol'], 1e-3)
            with self.assertRaises(FileExistsError):
                run_harness(output)

    def test_mismatch_fails_immediately_and_keeps_outputs(self):
        calls = []
        def wrong(model, data, length):
            traj, conf, costs = reference(model, data, length)
            return traj + 1, conf, costs
        def make(model, data):
            calls.append(1)
            return FakeSession()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'bad'
            with self.assertRaisesRegex(AssertionError, 'predeclared'):
                run_harness(output, session_factory=make, ref=wrong)
            self.assertEqual(len(calls), 1)
            record = json.loads((output / 'run.json').read_text())
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(record['current_case'], 'fixed_48')
            self.assertTrue((output / 'fixed_48/tracks.npz').is_file())
            self.assertEqual(json.loads((output / 'fixed_48/run.json').read_text())['status'], 'failed')
            self.assertFalse((output / 'fixed_64').exists())

    def test_full_snapshot_mutation_is_detected(self):
        class Mutating(FakeSession):
            def advance(self, incoming, length):
                if incoming is not None:
                    incoming.traj.setflags(write=True)
                    incoming.traj[0, 0, 0] += 1
                return super().advance(incoming, length)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'mutated'
            with self.assertRaisesRegex(RuntimeError, 'mutated'):
                run_harness(output, session_factory=lambda m, d: Mutating())
            failed = json.loads((output / 'fixed_48/run.json').read_text())
            self.assertFalse(failed['snapshot_audits'][-1]['unchanged'])

    def test_nonfinite_and_outside_bound_fail_without_relaxation(self):
        with self.assertRaisesRegex(AssertionError, 'nonfinite'):
            CHECKS.compare_arrays([np.nan], [np.nan], label='nan', atol=1e-4, rtol=1e-3)
        with self.assertRaisesRegex(AssertionError, 'predeclared'):
            CHECKS.compare_arrays([0.001], [0], label='drift', atol=1e-4, rtol=1e-3)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, '120 frames'):
                run_harness(Path(temp) / 'too-big', data=inputs(121))
            self.assertEqual(json.loads((Path(temp) / 'too-big/run.json').read_text())['model_load_count'], 0)

    def test_saved_reference_requires_exact_identity_and_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = inputs()
            traj, conf, costs = reference(None, data, 48)
            record = {'status': 'completed', 'chunk_size': 48, 'overlap': 8, 'seed': 0,
                      'input': data.input_info, 'hardware': HARDWARE, 'costs': costs}
            CHECKS.write_json(path / 'run.json', record)
            np.savez_compressed(path / 'tracks.npz', traj=traj, conf=conf, frame_ids=data.frame_ids,
                                query_ids=data.query_ids, query_uv=data.query_uv)
            _, _, metadata = CHECKS.load_saved_reference(path, data, HARDWARE, 48, 0)
            self.assertEqual(metadata['current_execution_passes'], 0)
            record['input'] = dict(data.input_info, processed_images_sha256='different-clip')
            CHECKS.write_json(path / 'run.json', record)
            with self.assertRaisesRegex(ValueError, 'input hash'):
                CHECKS.load_saved_reference(path, data, HARDWARE, 48, 0)
            record['input'] = data.input_info
            record['hardware'] = dict(HARDWARE, checkpoint_sha256='different-weights')
            CHECKS.write_json(path / 'run.json', record)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                CHECKS.load_saved_reference(path, data, HARDWARE, 48, 0)

    def test_fake_backend_cannot_be_reported_as_real_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'not-real'
            with self.assertRaisesRegex(ValueError, 'measured'):
                CHECKS.verify_policy_run(output, input_loader=inputs, model_loader=lambda: (object(), HARDWARE),
                                         reference_runner=reference,
                                         session_factory=lambda m, d: FakeSession(), require_real=True)
            self.assertEqual(json.loads((output / 'run.json').read_text())['status'], 'failed')

    def test_tracker_verification_reference_reuses_only_checked_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = inputs()
            traj, conf, costs = reference(None, data, 48)
            artifact = path / 'fixed_reference_48.npz'
            np.savez_compressed(artifact, traj=traj, conf=conf, source_frame_ids=data.frame_ids,
                                query_ids=data.query_ids, query_uv=data.query_uv)
            record = {'status': 'passed', 'execution_kind': 'real_cuda_correctness', 'seed': 0,
                      'hardware': HARDWARE, **data.input_info,
                      'artifacts': {'fixed_reference_48': {'file': artifact.name,
                                    'sha256': hashlib.sha256(artifact.read_bytes()).hexdigest()}},
                      'checks': [{'name': 'upstream_vs_stateful_fixed_48', 'status': 'passed',
                                  'reference_costs': costs}]}
            CHECKS.write_json(path / 'run.json', record)
            _, _, metadata = CHECKS.load_saved_reference(path, data, HARDWARE, 48, 0)
            self.assertEqual(metadata['format'], 'tracker_verification')
            record['artifacts']['fixed_reference_48']['sha256'] = 'wrong'
            CHECKS.write_json(path / 'run.json', record)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                CHECKS.load_saved_reference(path, data, HARDWARE, 48, 0)


class ThreeWayPolicyGPUChecks(unittest.TestCase):
    def test_expanded_gate_loads_once_fresh_trials_and_independent_random_replays(self):
        loaded, sessions, reference_lengths, resets = [], [], [], []

        class RecordingSession(FakeSession):
            def __init__(self):
                super().__init__()
                self.calls = []
            def advance(self, incoming, length):
                self.calls.append((incoming, length))
                return super().advance(incoming, length)

        def make(model, data):
            session = RecordingSession()
            sessions.append(session)
            return session
        def load():
            loaded.append(1)
            return object(), HARDWARE
        def upstream(model, data, length):
            reference_lengths.append(length)
            return reference(model, data, length)
        real_open = Path.open
        def forbid_annotation(path, *args, **kwargs):
            if str(path) == '/must/not/open/ground-truth.json':
                raise AssertionError('Verification must never read ground truth')
            return real_open(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as temp, patch.object(Path, 'open', forbid_annotation):
            output = Path(temp) / 'expanded'
            result = CHECKS.verify_policy_run(output, input_loader=lambda: inputs(version='0.2'),
                model_loader=load, reference_runner=upstream, session_factory=make,
                require_real=False, lengths=(32, 48, 64), reset_rng=lambda seed: resets.append(seed))
            self.assertEqual(result['status'], 'verified')
            self.assertFalse(result['real_gpu_verification'])
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(sessions), 12)
            self.assertEqual(len({id(s) for s in sessions}), 12)
            self.assertEqual(reference_lengths, [32, 48, 64])
            self.assertEqual(len(resets), 15)
            self.assertEqual(result['primary_cases'], list(CHECKS.THREE_WAY_CASES))
            self.assertEqual(len(result['checks']), 22)
            self.assertFalse(result['annotations_loaded'])
            shorten = result['case_records']['verification_shorten']
            self.assertEqual(shorten['costs']['n_passes'], 9)
            self.assertEqual(shorten['costs']['n_rejected_passes'], 4)
            self.assertEqual(shorten['costs']['encoded_frames_all_passes'], 344)
            self.assertEqual(shorten['ledger_audit']['retry_counts']['32'], 4)
            self.assertEqual(shorten['ledger_audit']['noninitial_retry_counts']['32'], 3)
            short_session = sessions[result['cases'].index('verification_shorten')]
            for first, second in ((0, 1), (2, 3), (4, 5), (6, 7)):
                self.assertIs(short_session.calls[first][0], short_session.calls[second][0])
                self.assertEqual([short_session.calls[first][1], short_session.calls[second][1]], [48, 32])
            for policy in ('random_threeway_direct', 'random_threeway_extend'):
                primary = result['case_records'][policy]
                replay = result['case_records'][policy + '_schedule_replay']
                repeated = result['case_records'][policy + '_repeat']
                self.assertEqual(replay['trial_kind'], 'independent_schedule_replay')
                self.assertEqual(replay['decisions'], [])
                self.assertEqual(replay['costs']['n_rejected_passes'], 0)
                self.assertEqual(primary['selected_windows'], replay['selected_windows'])
                self.assertEqual([x['decision']['action'] for x in primary['decisions']],
                                 [x['decision']['action'] for x in repeated['decisions']])
                self.assertTrue(all(a['unchanged'] for a in replay['snapshot_audits']))
                self.assertTrue((output / (policy + '_schedule_replay') / 'events.jsonl').exists())
            inspect = result['case_records']['random_threeway_extend']
            replay = result['case_records']['random_threeway_extend_schedule_replay']
            self.assertEqual(inspect['costs']['n_passes'], 6)
            self.assertEqual(replay['costs']['n_passes'], 3)
            self.assertEqual(inspect['decisions'][1]['observed_beyond_accepted_frames'], 16)

    def test_schedule_oracle_catches_a_repeatable_but_wrong_selector(self):
        from adaptive_point4d import runner
        original = runner._three_way_decision
        def always48(policy_name, **kwargs):
            answer = original(policy_name, **kwargs)
            if policy_name == 'random_threeway_direct':
                answer['action'] = 48  # Two calls to the broken selector would agree.
            return answer
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, '_three_way_decision', always48):
            output = Path(temp) / 'wrong-selector'
            with self.assertRaisesRegex(AssertionError, 'independent seeded schedule'):
                run_harness(output, data=inputs(version='0.2'), lengths=(32, 48, 64))
            record = json.loads((output / 'run.json').read_text())
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(record['current_case'], 'random_threeway_direct')
            self.assertTrue((output / 'random_threeway_direct/tracks.npz').exists())
            self.assertFalse((output / 'random_threeway_direct_schedule_replay').exists())
            self.assertEqual(record['tolerance']['rtol'], CHECKS.DEFAULT_RTOL)

    def test_missing_rejected_shortening_cost_is_not_hidden_by_matching_tracks(self):
        original = CHECKS.run_policy_session
        def omit_cost(*args, **kwargs):
            result = original(*args, **kwargs)
            if args[3] == 'verification_shorten':
                result.costs['n_rejected_passes'] = 0
            return result
        with tempfile.TemporaryDirectory() as temp, patch.object(CHECKS, 'run_policy_session', omit_cost):
            output = Path(temp) / 'hidden-cost'
            with self.assertRaisesRegex(AssertionError, 'cost ledger omitted'):
                run_harness(output, data=inputs(version='0.2'), lengths=(32, 48, 64))
            case = json.loads((output / 'verification_shorten/run.json').read_text())
            self.assertEqual(case['status'], 'failed')
            self.assertEqual(len(case['passes']), 9)

    def test_replay_uses_predicted_state_not_annotations_or_policy_executor(self):
        data = inputs(version='0.2')
        plan = CHECKS.declare_schedule('random_threeway_direct', 120, 0)
        self.assertEqual([step['action'] for step in plan], [64, 32, 64])
        calls = []
        class StateDependent(FakeSession):
            def advance(self, incoming, length):
                calls.append(incoming)
                return super().advance(incoming, length)
        with patch.object(CHECKS, 'run_policy_session', side_effect=AssertionError('Do not call the policy for its reference')):
            result = CHECKS.replay_declared_schedule(CHECKS.AuditedSession(StateDependent()), data, plan,
                                                     on_pass=lambda *args: None, on_event=lambda *args: None)
        self.assertIsNone(calls[0])
        self.assertEqual(calls[1].end_frame, 63)
        self.assertEqual(calls[2].end_frame, 87)
        self.assertEqual(result.snapshot.end_frame, 119)
        self.assertEqual(result.costs['n_passes'], 3)

    def test_three_way_optin_and_reference32_are_rejected_before_loading_when_absent(self):
        loaded = []
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'legacy-manifest'
            with self.assertRaisesRegex(ValueError, 'explicit v0.2'):
                CHECKS.verify_policy_run(output, input_loader=inputs,
                    model_loader=lambda: loaded.append(1), reference_runner=reference,
                    session_factory=lambda m, d: FakeSession(), require_real=False, lengths=(32, 48, 64))
            self.assertEqual(loaded, [])
            with self.assertRaisesRegex(ValueError, 'matching explicit verification menu'):
                run_harness(Path(temp) / 'unrequested32', saved_references={32: Path(temp) / 'reference'})

    def test_saved32_requires_explicit_menu_and_rejects_bad_array_layouts(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = inputs(version='0.2')
            traj, conf, costs = reference(None, data, 32)
            record = {'status': 'completed', 'chunk_size': 32, 'overlap': 8, 'seed': 0,
                      'input': data.input_info, 'hardware': HARDWARE, 'costs': costs}
            CHECKS.write_json(folder / 'run.json', record)
            def save(tracks):
                np.savez_compressed(folder / 'tracks.npz', traj=tracks, conf=conf, frame_ids=data.frame_ids,
                                    query_ids=data.query_ids, query_uv=data.query_uv)
            save(traj)
            with self.assertRaisesRegex(ValueError, 'explicit three-way'):
                CHECKS.load_saved_reference(folder, data, HARDWARE, 32, 0)
            CHECKS.load_saved_reference(folder, data, HARDWARE, 32, 0, allow_three_way=True)
            save(traj[:-1])
            with self.assertRaisesRegex(ValueError, 'incomplete array layout'):
                CHECKS.load_saved_reference(folder, data, HARDWARE, 32, 0, allow_three_way=True)
            save(np.full_like(traj, np.nan))
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                CHECKS.load_saved_reference(folder, data, HARDWARE, 32, 0, allow_three_way=True)


if __name__ == '__main__':
    unittest.main()
