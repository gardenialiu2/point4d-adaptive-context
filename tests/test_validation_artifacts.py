"""CPU artifact pipeline proof. Only the CUDA/hardware and Git boundary is mocked.

All images/annotations are analytic generated fixtures, never study data. The
production CLI has no synthetic-measurement bypass. These tests run its actual
warmups, immutable tracker, policy, callback journals, exports and scorer, then
audit those files and invoke the actual budget selector.
"""
import copy
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from adaptive_point4d import measurement_provenance as provenance
from adaptive_point4d.contracts import ChunkResult, GroundTruth, SequenceManifest
from adaptive_point4d.input_bridge import prepare_rgb_inputs
from adaptive_point4d.inputs import load_inputs
from adaptive_point4d.metrics import score_chunk_result
from adaptive_point4d.pointodyssey import write_manifest_dir
from adaptive_point4d.policies import load_policy_config
from adaptive_point4d.validation_artifacts import audit_validation_artifacts, export_validation_artifacts
from test_handoff import SceneBackend
from test_input_bridge import study, write

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('policy_producer_artifact_test', ROOT / 'scripts/run_policy.py')
PRODUCER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PRODUCER)


class CPUOnlyCUDABoundary(SceneBackend):
    """Test-only replacement for CUDA, never installed in production code."""
    measured = True
    failure_stage = None
    construction_count = 0

    def __init__(self, model, images, uv, overlap, cfg, device):
        super().__init__()
        self.phase = ('probe', 'warmup', 'measurement')[min(type(self).construction_count, 2)]
        type(self).construction_count += 1

    def encode(self, frames):
        if self.failure_stage == self.phase:
            raise OutOfMemoryError('CPU fixture simulated CUDA OOM')
        return super().encode(frames)

    def memory(self):
        return {'peak_cuda_allocated_bytes': 2**20, 'peak_cuda_reserved_bytes': 2**21}


# The actual producer stamps this class identity. It is patched only within the
# unit test's CUDA boundary, alongside the fabricated hardware returned by loader.
CPUOnlyCUDABoundary.__module__ = 'adaptive_point4d.handoff'
CPUOnlyCUDABoundary.__qualname__ = 'Point4DBackend'


class OutOfMemoryError(RuntimeError):
    pass


class TestCallbackError(RuntimeError):
    __test__ = False


def source_stamp():
    return {'source_revision': 'a' * 40, 'clean': True, **provenance._source_fields(ROOT)}


def hardware_stamp():
    return {'gpu': 'CPU UNIT FIXTURE ONLY', 'gpu_uuid': 'GPU-00000000-0000-0000-0000-000000000001',
            'gpu_total_memory_bytes': 2**30, 'torch_version': 'unit-test', 'cuda_version': 'unit-test',
            'precision': 'unit-test', 'upstream_commit': json.loads((ROOT / 'configs/upstream.json').read_text())['commit'],
            'checkpoint_sha256': 'b' * 64, 'backend_kind': 'point4d_cuda', 'frozen': True}


def produce(folder, runner_path, sequence_path, protocol_path, policy, repeat, config_id, source, failure_stage=None, config_path=None):
    pytest.importorskip('torch')
    CPUOnlyCUDABoundary.construction_count = 0
    with ExitStack() as stack:
        stack.enter_context(patch('adaptive_point4d.handoff.Point4DBackend', CPUOnlyCUDABoundary))
        stack.enter_context(patch.object(CPUOnlyCUDABoundary, 'failure_stage', failure_stage))
        stack.enter_context(patch('adaptive_point4d.backbone.load_frozen', return_value=(object(), hardware_stamp())))
        stack.enter_context(patch('adaptive_point4d.measurement_provenance.source_snapshot', return_value=source))
        stack.enter_context(patch.object(PRODUCER.subprocess, 'check_output', side_effect=lambda argv, **kw:
                                    source['source_revision'] + '\n' if argv[-1] == 'HEAD' else ''))
        stack.enter_context(patch('torch.cuda.manual_seed_all'))
        stack.enter_context(redirect_stdout(io.StringIO()))
        if failure_stage == 'callback':
            original = provenance.PolicyArtifactJournal.on_pass
            def fail_measured_callback(journal, *args):
                original(journal, *args)
                if journal.output == folder:
                    raise TestCallbackError('CPU fixture measured raw callback failed')
            stack.enter_context(patch.object(provenance.PolicyArtifactJournal, 'on_pass', fail_measured_callback))
        try:
            PRODUCER.main(['--manifest', str(runner_path), '--sequence-manifest', str(sequence_path),
                          '--policy', policy, '--measurement-protocol', str(protocol_path),
                          '--repeat-id', str(repeat), '--config-id', config_id, '--seed', '0', '--output', str(folder)]
                          + (['--policy-config', str(config_path)] if config_path else []))
        except (OutOfMemoryError, TestCallbackError):
            if failure_stage is None: raise
            return
    result = ChunkResult.from_dict(json.loads((folder / 'chunk_result.json').read_text()))
    manifest = SequenceManifest.from_dict(json.loads(sequence_path.read_text()))
    truth = GroundTruth.from_dict(json.loads((sequence_path.parent / 'ground_truth.json').read_text()))
    write(folder / 'score.json', {'sequence_id': result.sequence_id, 'config_id': result.config_id,
          'split': manifest.split, 'example_origin': manifest.example_origin,
          'measured_costs': True, 'score': score_chunk_result(result, truth).to_dict()})


def fixture(root, *, candidates=('fixed_48', 'fixed_32'), failure=None, long_clip=False):
    study_path, sources = study(root)
    if long_clip:
        folder = root / 'long-val'; folder.mkdir(); rgb = folder / 'rgbs'; rgb.mkdir()
        T, N = 80, 2
        xyz = np.zeros((T, N, 3)); xyz[..., 2] = 2.
        xyz[:, 0, 0] = -.2 + np.arange(T) * .002
        xyz[:, 1, 0] = .2 + np.arange(T) * .004
        K = np.array([[20., 0., 15.], [0., 20., 10.], [0., 0., 1.]])
        projected = xyz @ K.T
        annotation = folder / 'anno.npz'
        np.savez(annotation, trajs_3d=xyz, trajs_2d=projected[..., :2] / projected[..., 2:],
                 visibs=np.ones((T, N), bool), valids=np.ones((T, N), bool),
                 extrinsics=np.broadcast_to(np.eye(4), (T, 4, 4)), intrinsics=K)
        for frame in range(T): cv2.imwrite(str(rgb / f'rgb_{frame:05d}.png'), np.full((20, 30, 3), 80 + frame, np.uint8))
        imported, bridge = folder / 'imported', folder / 'bridge'
        write_manifest_dir(annotation, imported, 'new-val', 'new-val-family', 'val',
                           source_image_hw=(20, 30), lengths=(32, 48, 64), source_coordinates='world')
        prepare_rgb_inputs(imported, rgb, annotation, bridge)
        sources[1] = {'folder': folder, 'rgb': rgb, 'annotation': annotation, 'imported': imported, 'output': bridge}
        declared = json.loads(study_path.read_text()); row = declared['sequences'][1]
        for name, path in [('sequence_manifest', imported / 'sequence_manifest.json'),
                           ('ground_truth', imported / 'ground_truth.json'), ('runner_manifest', bridge / 'runner_manifest.json')]:
            row[name] = {'path': os.path.relpath(path, root), 'sha256': provenance.file_sha256(path)}
        write(study_path, declared)
    protocol = {'schema_version': 1, 'kind': 'policy_measurement_protocol_v1', 'repeat_seeds': [0, 0, 0], 'warmup_runs': 1}
    protocol_path = root / 'protocol.json'; write(protocol_path, protocol)
    configs = []
    for policy in candidates:
        effective = provenance.build_effective_config(policy, policy, load_policy_config(), protocol)
        configs.append({'config_id': policy, 'effective_config': effective, 'config_sha256': provenance.canonical_sha256(effective)})
    plan = {'schema_version': 1, 'kind': 'validation_artifact_plan_v1',
            'study_manifest': {'path': str(study_path), 'sha256': provenance.file_sha256(study_path)},
            'measurement_protocol': {'path': str(protocol_path), 'sha256': provenance.file_sha256(protocol_path)},
            'reference_config_id': 'fixed_48', 'configs': configs}
    plan_path = root / 'plan.json'; write(plan_path, plan)
    index = {'schema_version': 1, 'kind': 'policy_run_artifact_index_v1', 'runs': []}
    val = sources[1]; source = source_stamp()
    for policy in candidates:
        for repeat in range(3):
            folder = root / f'{policy}-{repeat}'
            produce(folder, val['output'] / 'runner_manifest.json', val['imported'] / 'sequence_manifest.json',
                    protocol_path, policy, repeat, policy, source,
                    failure_stage=failure[2] if failure and failure[:2] == (policy, repeat) else None)
            index['runs'].append({'config_id': policy, 'sequence_id': 'new-val', 'repeat_id': repeat,
                                 'run_dir': str(folder), 'score_path': str(folder / 'score.json')})
    index_path = root / 'index.json'; write(index_path, index)
    return plan_path, index_path, sources


class ValidationArtifactsTest(unittest.TestCase):
    def audit(self, plan, index):
        # Git cannot include these in-progress uncommitted files. The production
        # source-tree verifier is covered separately below; no public bypass exists.
        with patch('adaptive_point4d.validation_artifacts.verify_source_snapshot'):
            return audit_validation_artifacts(plan, index)

    def test_actual_producer_artifacts_to_canonical_to_selector_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, _ = fixture(root)
            canonical, receipt = self.audit(plan, index)
            self.assertEqual(len(canonical['records']), 6)
            self.assertTrue(receipt['actual_scores_recomputed'])
            self.assertTrue(receipt['global_split_isolation_verified'])
            self.assertEqual(canonical['reference_config_id'], 'fixed_48')
            self.assertEqual(len(receipt['selection_preview']['selections']), 3)
            self.assertTrue(all(row['n_scored_valid_observations'] == 10 for row in canonical['records']))
            self.assertTrue(all(row['n_missing_predictions'] == 0 for row in canonical['records']))
            self.assertTrue(all(len(row['warmups']) == 1 for row in receipt['artifacts']))
            output = root / 'canonical.json'
            with patch('adaptive_point4d.validation_artifacts.verify_source_snapshot'):
                export_validation_artifacts(plan, index, output)
                with self.assertRaisesRegex(ValueError, 'overwrite'):
                    export_validation_artifacts(plan, index, output)
            self.assertEqual(json.loads(output.read_text()), canonical)

    def test_missing_repeat_fails_and_retains_audit_failure_without_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, _ = fixture(root)
            raw = json.loads(index.read_text()); raw['runs'].pop(); write(index, raw)
            output = root / 'canonical.json'
            with self.assertRaisesRegex(ValueError, 'Missing complete'):
                export_validation_artifacts(plan, index, output)
            self.assertFalse(output.exists())
            self.assertEqual(json.loads(output.with_suffix('.json.audit.json').read_text())['status'], 'failed')

    def test_tampered_actual_score_tracks_rgb_and_warmup_are_rejected(self):
        for mutation, expected in [('score', 'recomputed'), ('tracks', 'array mismatch'),
                                   ('rgb', 'RGB/query hashes'), ('warmup', 'identical policy')]:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); plan, index, sources = fixture(root)
                folder = root / 'fixed_32-0'
                if mutation == 'score':
                    path = folder / 'score.json'; raw = json.loads(path.read_text()); raw['score']['epe'] = 0.; write(path, raw)
                elif mutation == 'tracks':
                    path = folder / 'tracks.npz'
                    with np.load(path) as saved: arrays = {key: saved[key] for key in saved.files}
                    arrays['traj'] = arrays['traj'] + .1; np.savez_compressed(path, **arrays)
                elif mutation == 'rgb':
                    path = sources[1]['rgb'] / 'rgb_00000.png'
                    cv2.imwrite(str(path), np.full((20, 30, 3), 255, np.uint8))
                else:
                    path = folder / 'warmup-00/run.json'; raw = json.loads(path.read_text()); raw['seed'] = 9; write(path, raw)
                with self.assertRaisesRegex(ValueError, expected): self.audit(plan, index)

    def test_synthetic_backend_old_scope_and_mixed_hardware_cannot_claim_measurement(self):
        for mutation, expected in [('backend', 'Synthetic'), ('scope', 'legacy/unmeasured'), ('hardware', 'Mixed source')]:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); plan, index, _ = fixture(root)
                path = root / 'fixed_48-0/run.json'; run = json.loads(path.read_text())
                if mutation == 'backend': run['execution_backend']['kind'] = 'synthetic'
                elif mutation == 'scope': run['runtime_scope'] = 'upstream_longtrack_wall'
                else: run['hardware']['gpu_uuid'] = 'GPU-00000000-0000-0000-0000-000000000002'
                write(path, run)
                with self.assertRaisesRegex(ValueError, expected): self.audit(plan, index)

    def test_failed_measured_candidate_preserved_reference_fails_and_preflight_rejected(self):
        for policy, stage, expected in [('fixed_32', 'measurement', None), ('fixed_48', 'measurement', 'Invalid fixed48 reference'),
                                         ('fixed_32', 'model_loading', 'Preflight'), ('fixed_32', 'warmup', 'Preflight')]:
            with self.subTest(policy=policy, stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); plan, index, _ = fixture(root, failure=(policy, 0, 'measurement'))
                folder = root / f'{policy}-0'; path = folder / 'run.json'; run = json.loads(path.read_text())
                # The OOM artifacts were emitted by the actual producer and
                # runner failure callback. Only preflight-stage negative cases
                # alter the recorded stage to check exclusion.
                run.update(failure_stage=stage); write(path, run)
                if expected:
                    with self.assertRaisesRegex(ValueError, expected): self.audit(plan, index)
                else:
                    canonical, receipt = self.audit(plan, index)
                    failed = [r for r in canonical['records'] if r['config_id'] == policy and r['repeat_id'] == 0][0]
                    self.assertEqual(failed['status'], 'oom')
                    self.assertIsNone(failed['provenance']['score_sha256'])
                    self.assertFalse(receipt['selection_preview']['config_summaries'][policy]['feasible'])
                    self.assertTrue(all(s['reference_fallback_selected'] for s in receipt['selection_preview']['selections']))

    def test_rejected48_retry_raw_ledger_and_selected_stitching_cannot_be_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, index, _ = fixture(root, candidates=('fixed_48', 'random_threeway_extend'), long_clip=True)
            canonical, _ = self.audit(plan, index)
            self.assertEqual(len(canonical['records']), 6)
            run_path = root / 'random_threeway_extend-0/run.json'; run = json.loads(run_path.read_text())
            self.assertGreater(run['costs']['n_rejected_passes'], 0)
            self.assertEqual([p['requested_length'] for p in run['passes'][:2]], [48, 64])
            # Removing just the rejected pass from the reported ledger must fail,
            # even though the chosen output trajectory and saved score still exist.
            run['passes'].pop(0); write(run_path, run)
            with self.assertRaisesRegex(ValueError, 'completed-pass ledger'): self.audit(plan, index)

    def test_jointly_edited_decision_identity_rejected_in_measurement_and_warmup(self):
        for phase in ('measurement', 'warmup'):
            for field, value in [('policy_name', 'fixed_64'), ('sequence_id', 'other-video'),
                                 ('policy_version', '0.2'), ('seed', 1234)]:
                with self.subTest(phase=phase, field=field), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory); plan, index, _ = fixture(root, candidates=('fixed_48',))
                    folder = root / 'fixed_48-0'
                    if phase == 'warmup': folder /= 'warmup-00'
                    path = folder / 'run.json'; run = json.loads(path.read_text())
                    run['decisions'][0]['decision'][field] = value; write(path, run)
                    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
                    for event in events:
                        if event['event'] == 'decision_committed': event['decision'][field] = value
                    (folder / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
                    with self.assertRaisesRegex(ValueError, 'contract differs|different seed'):
                        self.audit(plan, index)

    def test_same_processed_pixels_do_not_hide_changed_source_rgb_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, sources = fixture(root, candidates=('fixed_48',))
            # PNG permits trailing bytes; decoding remains identical while the
            # frozen original source-byte identity changes.
            path = sources[1]['rgb'] / 'rgb_00000.png'
            with path.open('ab') as stream: stream.write(b'changed source bytes')
            with self.assertRaisesRegex(ValueError, 'source RGB byte/listing'): self.audit(plan, index)

    def test_actual_callback_failure_retained_but_actual_warmup_failure_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, _ = fixture(root, failure=('fixed_32', 0, 'callback'))
            canonical, receipt = self.audit(plan, index)
            self.assertEqual(canonical['records'][0]['status'], 'failed')
            self.assertFalse(receipt['selection_preview']['config_summaries']['fixed_32']['feasible'])
            self.assertEqual(receipt['artifacts'][0]['attempt']['status'], 'partial_failed_policy_or_callback')
            self.assertEqual(len(receipt['artifacts'][0]['attempt']['raw_files_sha256']), 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, _ = fixture(root, failure=('fixed_32', 0, 'warmup'))
            with self.assertRaisesRegex(ValueError, 'fresh session|warmup count'): self.audit(plan, index)

    def test_global_split_family_leak_and_train_index_record_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, _ = fixture(root)
            raw = json.loads(index.read_text()); raw['runs'][0]['sequence_id'] = 'new-train'; write(index, raw)
            with self.assertRaisesRegex(ValueError, 'non-validation'): self.audit(plan, index)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); plan, index, sources = fixture(root)
            manifest_path = sources[0]['imported'] / 'sequence_manifest.json'
            manifest = json.loads(manifest_path.read_text()); manifest['scene_family_id'] = 'new-val-family'; write(manifest_path, manifest)
            study_path = root / 'study.json'; declared = json.loads(study_path.read_text())
            declared['sequences'][0]['scene_family_id'] = 'new-val-family'
            declared['sequences'][0]['sequence_manifest']['sha256'] = provenance.file_sha256(manifest_path)
            runner_path = sources[0]['output'] / 'runner_manifest.json'; runner = json.loads(runner_path.read_text())
            runner['input_bridge']['sequence_manifest_sha256'] = provenance.file_sha256(manifest_path); write(runner_path, runner)
            declared['sequences'][0]['runner_manifest']['sha256'] = provenance.file_sha256(runner_path); write(study_path, declared)
            planned = json.loads(plan.read_text()); planned['study_manifest']['sha256'] = provenance.file_sha256(study_path); write(plan, planned)
            with self.assertRaisesRegex(ValueError, 'scene families|split|family'): self.audit(plan, index)

    def test_source_tree_bytes_and_gpu_uuid_unknown_fail_closed(self):
        source = source_stamp()
        with patch.object(provenance.subprocess, 'check_output', side_effect=lambda argv:
                          (ROOT / argv[-1].split(':', 1)[1]).read_bytes()):
            provenance.verify_source_snapshot(source)
        with patch.object(provenance.subprocess, 'check_output', return_value=b'wrong tree bytes'):
            with self.assertRaisesRegex(ValueError, 'actual Git commit tree'): provenance.verify_source_snapshot(source)
        from adaptive_point4d.backbone import actual_gpu_uuid
        from types import SimpleNamespace
        self.assertIsNone(actual_gpu_uuid(SimpleNamespace()))
        self.assertIsNone(actual_gpu_uuid(SimpleNamespace(uuid='unknown')))
        self.assertEqual(actual_gpu_uuid(SimpleNamespace(uuid=bytes(16))), 'GPU-00000000-0000-0000-0000-000000000000')


if __name__ == '__main__':
    unittest.main()
