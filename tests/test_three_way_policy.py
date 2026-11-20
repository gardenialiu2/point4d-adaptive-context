"""Three-way execution semantics, independent of CUDA and tracking accuracy."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adaptive_point4d.contracts import ChunkResult, PolicyDecision, QuerySpec, SequenceManifest
from adaptive_point4d.runner import policy_contract, run_policy_session


def frozen(array):
    array = np.ascontiguousarray(array)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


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


class AnalyticSession:
    """Different window sizes change predictions; no shared mutable state exists."""
    def __init__(self, count, clock=None):
        self.frame_count = count
        self.query_count = 2
        self.clock = clock
        self.calls = []

    def initial(self, length=48):
        return self.advance(None, length)

    def advance(self, incoming, length):
        start = 0 if incoming is None else incoming.end_frame - 7
        end = min(start + length, self.frame_count) - 1
        size = end - start + 1
        self.calls.append({'incoming': incoming, 'requested': length, 'start': start, 'end': end})
        raw = np.zeros((size, 2, 3), np.float32)
        raw[:, :, 0] = np.arange(start, end + 1)[:, None] / 100
        raw[:, :, 1] = size / 100
        confidence = np.full((size, 2), size + 25, np.float32)
        traj = np.zeros((end + 1, 2, 3), np.float32)
        conf = np.zeros((end + 1, 2), np.float32)
        if incoming is not None:
            traj[:len(incoming.traj)] = incoming.traj
            conf[:len(incoming.conf)] = incoming.conf
        traj[start:], conf[start:] = raw, confidence
        cost = size / 10
        if self.clock:
            self.clock.value += cost
        part = Pass(start, end, size, size < length, frozen(raw), frozen(raw), frozen(confidence),
                    {'runtime_s': cost, 'peak_cuda_allocated_bytes': 2**20,
                     'peak_cuda_reserved_bytes': 2**21, 'n_passes': 1, 'measured': False})
        prefix = () if incoming is None else incoming.passes
        identity = ('initial' if incoming is None else incoming.state_id) + f'/{length}'
        return Snapshot(identity, start, end, end if end == self.frame_count - 1 else end - 8,
                        frozen(traj), frozen(conf), prefix + (part,))


def manifest(count, version='0.2', offset=100):
    return SequenceManifest(version, 'three-way-unit', 'scene', 'val', 'short_occlusion',
                            'synthetic_fixture', list(range(offset, offset + count)), 1, 4, 6,
                            [QuerySpec('p0', (1, 1), 'object'), QuerySpec('p1', (3, 2), 'object')],
                            '/must/not/read/annotations.json', 'frame0_camera', 8,
                            [32, 48, 64] if version == '0.2' else [48, 64])


class ThreeWayPolicyTest(unittest.TestCase):
    def test_fixed32_requires_explicit_version_and_round_trips(self):
        session = AnalyticSession(100)
        run = run_policy_session(session, manifest(100), np.arange(100, 200), 'fixed_32')
        self.assertEqual([p['requested'] for p in session.calls], [32, 32, 32, 32])
        self.assertEqual([(w.start, w.end) for w in run.result.windows],
                         [(100, 131), (124, 155), (148, 179), (172, 199)])
        self.assertEqual(run.result.result_version, '0.2')
        self.assertEqual(ChunkResult.from_dict(run.result.to_dict()).length, 32)
        for record in run.decisions:
            decision = PolicyDecision.from_dict(record['decision'])
            self.assertEqual((decision.policy_version, decision.action), ('0.2', 32))
        with self.assertRaisesRegex(ValueError, 'manifest_version=0.2'):
            run_policy_session(AnalyticSession(100), manifest(100, '0.1'), np.arange(100, 200), 'fixed_32')

    def test_shorten_retries_same_state_and_charges_discarded_peek(self):
        clock = Clock()
        session = AnalyticSession(100, clock)
        raw = []
        with patch('adaptive_point4d.runner.time.perf_counter', clock):
            run = run_policy_session(session, manifest(100), np.arange(100, 200),
                                     'verification_shorten',
                                     on_pass=lambda number, part, record: raw.append((number, part, dict(record))))
        self.assertEqual([call['requested'] for call in session.calls], [48, 32, 48, 32, 48, 32, 48])
        self.assertEqual([call['start'] for call in session.calls], [0, 0, 24, 24, 48, 48, 72])
        for standard, short in [(0, 1), (2, 3), (4, 5)]:
            self.assertIs(session.calls[standard]['incoming'], session.calls[short]['incoming'])
            self.assertEqual(run.passes[standard]['input_state_id'], run.passes[short]['input_state_id'])
            self.assertFalse(run.passes[standard]['accepted'])
            self.assertTrue(run.passes[short]['accepted'])
        self.assertEqual(run.costs['n_passes'], 7)
        self.assertEqual(run.costs['n_rejected_passes'], 3)
        self.assertEqual(run.costs['encoded_frames_all_passes'], 268)
        self.assertAlmostEqual(run.costs['inference_pass_seconds'], 26.8)
        self.assertAlmostEqual(run.costs['runtime_s'], 26.8)
        self.assertEqual(len(raw), 7)
        first = run.decisions[0]
        self.assertEqual((first['furthest_observed_model_frame'], first['accepted_model_endpoint']), (47, 31))
        self.assertEqual((first['furthest_observed_source_frame'], first['accepted_source_endpoint']), (147, 131))
        self.assertEqual(first['observed_beyond_accepted_frames'], 16)
        self.assertEqual(run.costs['max_observed_beyond_accepted_frames'], 16)
        self.assertTrue(all(d['features'] is None for d in run.decisions))
        self.assertTrue(run.result.optional_signals['policy_execution']['verification_only'])
        self.assertIsNone(run.result.optional_signals['policy_execution']['low_confidence_threshold'])
        fixed = run_policy_session(AnalyticSession(100), manifest(100), np.arange(100, 200), 'fixed_32')
        np.testing.assert_array_equal(run.snapshot.traj, fixed.snapshot.traj)
        np.testing.assert_array_equal(run.snapshot.conf, fixed.snapshot.conf)
        ChunkResult.from_dict(run.result.to_dict())

    def test_terminal48_peek_can_still_shorten(self):
        for count, gap in [(40, 8), (48, 16)]:
            session = AnalyticSession(count)
            run = run_policy_session(session, manifest(count), np.arange(100, 100 + count), 'verification_shorten')
            self.assertEqual([x['requested'] for x in session.calls], [48, 32, 48])
            self.assertEqual(run.decisions[0]['decision']['action'], 'shorten')
            self.assertEqual(run.decisions[0]['observed_beyond_accepted_frames'], gap)
            self.assertEqual(run.decisions[-1]['decision']['reason'], 'all_terminal_actions_have_identical_context')
            legacy_session = AnalyticSession(count)
            run_policy_session(legacy_session, manifest(count, '0.1'), np.arange(100, 100 + count), 'verification_extend')
            self.assertEqual(len(legacy_session.calls), 1)
        for count in (20, 32):
            session = AnalyticSession(count)
            run_policy_session(session, manifest(count), np.arange(100, 100 + count), 'verification_shorten')
            self.assertEqual([x['requested'] for x in session.calls], [48])

    def test_new_random_menus_cover_three_actions_and_repeat(self):
        direct, extended = set(), set()
        for seed in range(6):
            first = run_policy_session(AnalyticSession(400), manifest(400), np.arange(100, 500),
                                       'random_threeway_direct', seed=seed)
            repeat = run_policy_session(AnalyticSession(400), manifest(400), np.arange(100, 500),
                                        'random_threeway_direct', seed=seed)
            choices = [d['decision']['action'] for d in first.decisions]
            self.assertEqual(choices, [d['decision']['action'] for d in repeat.decisions])
            self.assertTrue(all(d['decision']['policy_version'] == '0.2' for d in first.decisions))
            direct.update(choices)
            run = run_policy_session(AnalyticSession(400), manifest(400), np.arange(100, 500),
                                     'random_threeway_extend', seed=seed)
            extended.update(d['decision']['action'] for d in run.decisions)
            for entry in run.passes:
                if entry['stage'] == 'shortening':
                    self.assertEqual(entry['requested_length'], 32)
        self.assertEqual(direct, {32, 48, 64})
        self.assertEqual(extended, {'shorten', 'accept', 'extend'})

    def test_legacy_random_stays_two_way_even_on_three_way_manifest(self):
        for version in ('0.1', '0.2'):
            run = run_policy_session(AnalyticSession(500), manifest(500, version), np.arange(100, 600),
                                     'random_direct', seed=9)
            self.assertTrue(all(d['decision']['action'] in (48, 64) for d in run.decisions))
            self.assertTrue(all(d['decision']['policy_version'] == '0.1' for d in run.decisions))
            self.assertEqual(run.result.optional_signals['policy_execution']['candidate_lengths'], [48, 64])
            self.assertEqual(run.result.result_version, version)

    def test_missing_frozen_three_way_selectors_fail_explicitly(self):
        for policy in ('learned_threeway_direct', 'confidence_threeway_direct', 'confidence_threeway_extend'):
            with self.assertRaisesRegex(ValueError, 'Part B must supply'):
                policy_contract(policy, manifest(100))
        self.assertEqual(policy_contract('random_threeway_extend', manifest(100))['candidate_lengths'], [32, 48, 64])

    def test_real_tracker_snapshot_api_supports_shorten_path_on_cpu(self):
        # Exercise the production snapshot code with its deterministic test backend.
        # This is still a CPU implementation check, not Point4D GPU evidence.
        import runpy
        from adaptive_point4d.handoff import TrackerSession
        backend = runpy.run_path(str(ROOT / 'tests/test_handoff.py'))['SceneBackend']()
        images = np.zeros((100, 4, 6, 3), dtype=np.uint8)
        uv = np.asarray([[1, 1], [3, 2]], np.float32)
        session = TrackerSession(None, images, uv, backend=backend)
        run = run_policy_session(session, manifest(100), np.arange(100, 200), 'verification_shorten')
        self.assertEqual(run.snapshot.end_frame, 99)
        self.assertEqual(run.costs['n_rejected_passes'], 3)
        self.assertFalse(run.costs['measured'])
        self.assertEqual(run.result.result_version, '0.2')
        self.assertTrue(all(not p.traj_global.flags.writeable for p in run.snapshot.passes))


if __name__ == '__main__':
    unittest.main()
