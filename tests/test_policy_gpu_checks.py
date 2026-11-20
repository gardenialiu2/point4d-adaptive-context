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


def inputs(count=120, queries=2):
    ids = np.asarray(['point-0', 'point-1'])
    uv = np.asarray([[1, 1], [3, 2]], dtype=np.float32)
    source = np.arange(700, 700 + count)
    manifest = SequenceManifest('0.1', 'cpu-test', 'scene', 'val', 'short_occlusion',
                                'synthetic_fixture', source.tolist(), 1, 4, 6,
                                [QuerySpec(str(i), tuple(p), 'object') for i, p in zip(ids, uv)],
                                '/must/not/open/ground-truth.json', 'frame0_camera', 8, [48, 64])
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


if __name__ == '__main__':
    unittest.main()
