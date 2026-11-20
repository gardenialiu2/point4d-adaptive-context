"""Policy execution correctness with a deterministic immutable tracking stand-in."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adaptive_point4d.contracts import ChunkResult, QuerySpec, SequenceManifest
from adaptive_point4d.runner import run_policy_session


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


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
    def __init__(self, frame_count, clock=None, confidence=None):
        self.frame_count = frame_count
        self.query_count = 2
        self.calls = []
        self.clock = clock
        self.confidence = confidence or {48: 0.1, 64: 0.9}

    def initial(self, length=48):
        return self._run(None, length)

    def advance(self, snapshot, length):
        return self._run(snapshot, length)

    def _run(self, incoming, requested):
        start = 0 if incoming is None else incoming.end_frame - 7
        end = min(start + requested, self.frame_count) - 1
        size = end - start + 1
        source = 'init' if incoming is None else incoming.state_id
        self.calls.append((source, requested, start, end))
        prediction = np.zeros((size, 2, 3), dtype=np.float32)
        prediction[:, :, 0] = np.arange(start, end + 1)[:, None]
        prediction[:, :, 1] = requested
        confidence = np.full((size, 2), self.confidence[requested], dtype=np.float32)
        traj = np.zeros((end + 1, 2, 3), dtype=np.float32)
        conf = np.zeros((end + 1, 2), dtype=np.float32)
        if incoming is not None:
            traj[:len(incoming.traj)] = incoming.traj
            conf[:len(incoming.conf)] = incoming.conf
        traj[start:] = prediction
        conf[start:] = confidence
        for value in (prediction, confidence, traj, conf):
            value.setflags(write=False)
        chunk = Pass(start, end, size, size < requested, prediction, prediction, confidence,
                     {'runtime_s': 2.0, 'peak_cuda_allocated_bytes': 2**20,
                      'peak_cuda_reserved_bytes': 2 * 2**20, 'encoded_frames': size,
                      'n_passes': 1, 'measured': False})
        if self.clock:
            self.clock.now += 2.0
        prior = () if incoming is None else incoming.passes
        return Snapshot(f'{source}/{requested}', start, end,
                        end if end == self.frame_count - 1 else end - 8,
                        traj, conf, prior + (chunk,))


def manifest(count, offset=0):
    return SequenceManifest('0.1', 'unit-clip', 'unit-scene', 'val', 'short_occlusion',
                            'synthetic_fixture', list(range(offset, offset + count)), 1,
                            294, 518, [QuerySpec('p0', (10, 20), 'object'),
                                       QuerySpec('p1', (30, 40), 'object')],
                            '/this/file/must/not/be/read.json', 'frame0_camera', 8, [48, 64])


class PolicyExecutionTest(unittest.TestCase):
    def test_extension_uses_same_input_and_charges_rejected_passes(self):
        clock = Clock()
        session = FakeSession(144, clock)
        with patch('adaptive_point4d.runner.time.perf_counter', clock):
            run = run_policy_session(session, manifest(144, 100), np.arange(100, 244),
                                     'confidence_extend')
        self.assertEqual([c[1] for c in session.calls], [48, 64, 48, 64, 48])
        self.assertEqual(session.calls[0][0], session.calls[1][0])
        self.assertEqual(session.calls[2][0], session.calls[3][0])
        self.assertEqual(run.costs['n_passes'], 5)
        self.assertEqual(run.costs['n_rejected_passes'], 2)
        self.assertEqual(run.costs['n_accepted_passes'], 3)
        self.assertEqual(run.costs['runtime_s'], 10.0)
        self.assertEqual(run.costs['inference_pass_seconds'], 10.0)
        self.assertEqual(run.costs['encoded_frames_all_passes'], 48 + 64 + 48 + 64 + 32)
        self.assertEqual(run.result.frame_ids, list(range(100, 244)))
        self.assertEqual([(w.start, w.end) for w in run.result.windows], [(100, 163), (156, 219), (212, 243)])
        self.assertEqual(run.decisions[-1]['decision']['reason'],
                         'terminal_standard_pass_has_no_additional_context')
        self.assertEqual(run.result.costs.n_passes, 5)
        self.assertFalse(run.result.costs.measured)
        ChunkResult.from_dict(run.result.to_dict())

    def test_direct_confidence_only_sees_latest_accepted_chunk(self):
        session = FakeSession(200)
        run = run_policy_session(session, manifest(200), np.arange(200), 'confidence_direct')
        self.assertEqual([c[1] for c in session.calls], [48, 64, 48, 64])
        self.assertEqual(run.decisions[0]['decision']['reason'], 'bootstrap_fixed_48_no_previous_confidence')
        self.assertEqual(run.decisions[1]['features']['confidence_median'], float(np.float32(0.1)))
        self.assertEqual(run.decisions[2]['features']['confidence_median'], float(np.float32(0.9)))
        self.assertEqual(run.costs['n_rejected_passes'], 0)

    def test_terminal_does_not_rerun_identical_context(self):
        for count in (12, 48):
            session = FakeSession(count)
            run = run_policy_session(session, manifest(count), np.arange(count), 'confidence_extend')
            self.assertEqual(len(session.calls), 1)
            self.assertEqual(run.decisions[0]['decision']['action'], 'accept')

    def test_random_policy_seeds_vary_by_decision_and_repeat(self):
        runs = [run_policy_session(FakeSession(400), manifest(400), np.arange(400),
                                   'random_direct', seed=123) for _ in range(2)]
        first = [x['decision']['seed'] for x in runs[0].decisions]
        self.assertEqual(len(first), len(set(first)))
        self.assertEqual([x['decision']['action'] for x in runs[0].decisions],
                         [x['decision']['action'] for x in runs[1].decisions])

    def test_rejects_mutating_session_and_logs_failed_attempt(self):
        class BrokenSession(FakeSession):
            def advance(self, incoming, length):
                incoming.traj.setflags(write=True)
                incoming.traj[0, 0, 0] += 100
                return super().advance(incoming, length)
        with self.assertRaisesRegex(RuntimeError, 'mutated'):
            run_policy_session(BrokenSession(100), manifest(100), np.arange(100), 'fixed_48')
        class FailingSession(FakeSession):
            def initial(self, length=48):
                raise RuntimeError('simulated OOM')
        events = []
        with self.assertRaisesRegex(RuntimeError, 'simulated OOM'):
            run_policy_session(FailingSession(100), manifest(100), np.arange(100),
                               'fixed_48', on_event=events.append)
        self.assertEqual([x['event'] for x in events], ['pass_started', 'pass_failed'])
        self.assertEqual(events[-1]['requested_length'], 48)

    def test_retains_raw_rejected_arrays_and_never_opens_annotations(self):
        saved = []
        run = run_policy_session(FakeSession(80), manifest(80), np.arange(80), 'confidence_extend',
                                 on_pass=lambda i, p, r: saved.append((i, p.traj_global.copy(), r['input_state_id'])))
        self.assertEqual(len(saved), 3)
        self.assertEqual(saved[0][1].shape, (48, 2, 3))
        self.assertEqual(saved[1][1].shape, (64, 2, 3))
        self.assertEqual(saved[0][2], saved[1][2])
        self.assertFalse(run.passes[0]['accepted'])
        self.assertTrue(run.passes[1]['accepted'])

    def test_fixed_policy_matches_pure_session_continuation(self):
        session = FakeSession(120)
        expected = session.initial(64)
        expected = session.advance(expected, 64)
        run = run_policy_session(FakeSession(120), manifest(120), np.arange(120), 'fixed_64')
        np.testing.assert_array_equal(run.snapshot.traj, expected.traj)
        np.testing.assert_array_equal(run.snapshot.conf, expected.conf)
        self.assertEqual(run.costs['n_passes'], 2)

    def test_scripted_verification_modes_do_not_use_confidence(self):
        accept = run_policy_session(FakeSession(120, confidence={48: 0.0, 64: 0.0}),
                                    manifest(120), np.arange(120), 'verification_accept')
        extend = run_policy_session(FakeSession(120, confidence={48: 100.0, 64: 100.0}),
                                    manifest(120), np.arange(120), 'verification_extend')
        self.assertEqual(accept.costs['n_rejected_passes'], 0)
        self.assertEqual(extend.costs['n_rejected_passes'], 2)
        self.assertEqual(extend.costs['n_passes'], 4)
        self.assertTrue(extend.result.optional_signals['policy_execution']['verification_only'])
        self.assertTrue(all(d['features'] is None for d in accept.decisions + extend.decisions))

    def test_cli_refuses_overwrite_and_keeps_failed_record(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'new-output'
            command = [sys.executable, str(ROOT / 'scripts/run_policy.py'), '--manifest', str(Path(temp) / 'missing.json'),
                       '--sequence-manifest', str(Path(temp) / 'also-missing.json'), '--policy', 'fixed_48',
                       '--output', str(output), '--dry-run']
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(first.returncode, 0)
            record = json.loads((output / 'run.json').read_text())
            self.assertEqual(record['status'], 'failed')
            before = (output / 'run.json').read_bytes()
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual((output / 'run.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
