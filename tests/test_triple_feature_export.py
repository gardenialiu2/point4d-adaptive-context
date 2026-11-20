"""Triple feature availability boundaries, without CUDA, labels, or real data."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.contracts import ChunkResult, FeatureRecord
from adaptive_point4d import triple_features as exporter

SPEC = importlib.util.spec_from_file_location('pair_feature_fixture', ROOT / 'tests/test_pair_feature_export.py')
PAIR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PAIR)


def fixture(folder):
    PAIR.fixture(folder)
    run = json.loads((folder / 'run.json').read_text())
    run['sequence_manifest']['manifest_version'] = '0.2'
    run['sequence_manifest']['lengths'] = [32, 48, 64]
    (folder / 'run.json').write_text(json.dumps(run))
    (folder / 'triple_record.json').write_text(json.dumps({
        'triple_version': '0.2', 'triple_id': 'actual-three-way-id', 'sequence_id': 'clip',
        'query_ids': ['b', 'a'], 'incoming_state_id': 'actual-prefix-state',
        'branch_32': {'path': 'NEVER-READ-SHORT-BRANCH.json'},
        'branch_48': {'path': 'NEVER-READ-STITCHED-BRANCH.json'},
        'branch_64': {'path': 'NEVER-READ-LONG-BRANCH.json'}}))
    (folder / 'paired_record.json').unlink()
    (folder / 'branch_32').mkdir()
    np.savez_compressed(folder / 'branch_32/pass_000.npz', confidence=np.full((32, 2), -1e9),
                        traj_global=np.ones((32, 2, 3)), pred_local=np.ones((32, 2, 3)),
                        frame_ids=np.arange(1080, 1112), model_frame_ids=np.arange(80, 112))
    ledger = json.loads((folder / 'pass_ledger.json').read_text())
    ledger['branch_32'] = [{'raw_output': 'branch_32/pass_000.npz'}]
    (folder / 'pass_ledger.json').write_text(json.dumps(ledger))
    return folder


def features(folder, stage):
    return json.loads((folder / stage / 'features.json').read_text())


class TripleFeatureExportTest(unittest.TestCase):
    def test_stage_ids_query_order_windows_versions_and_placeholder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            result = exporter.export_triple_features(source, root / 'features')
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['triple_id'], 'actual-three-way-id')
            direct = FeatureRecord.from_dict(features(root / 'features', 'previous_accepted'))
            extend = FeatureRecord.from_dict(features(root / 'features', 'standard_pass'))
            self.assertEqual(direct.state_id, 'actual-prefix-state')
            self.assertEqual(extend.state_id, 'actual-standard-state')
            self.assertEqual(direct.query_ids, ['b', 'a'])
            self.assertAlmostEqual(direct.confidence_median, .2, places=6)
            self.assertAlmostEqual(extend.confidence_median, .5, places=6)
            for stage, expected in [('previous_accepted', [1040, 1087]), ('standard_pass', [1080, 1127])]:
                scoped = ChunkResult.from_dict(json.loads((root / 'features' / stage / 'chunk_result.json').read_text()))
                self.assertEqual(scoped.result_version, '0.2')
                self.assertEqual([scoped.frame_ids[0], scoped.frame_ids[-1]], expected)
                self.assertEqual(len(scoped.windows), 1)
                self.assertEqual(scoped.costs.n_passes, 1)
            cfg = json.loads((root / 'features/feature_config.json').read_text())
            self.assertFalse(cfg['threshold_tuned'])
            self.assertIn('uncalibrated', cfg['confidence_semantics'])
            self.assertFalse(result['ground_truth_loaded'])
            self.assertFalse(result['branch_32_predictions_loaded'])
            self.assertFalse(result['branch_64_predictions_loaded'])

    def test_only_two_allowed_raw_files_opened_without_pickle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            opened = []
            original = np.load
            def scoped(path, *args, **kwargs):
                opened.append(Path(path).relative_to(source.resolve()).as_posix())
                self.assertIs(kwargs.get('allow_pickle'), False)
                return original(path, *args, **kwargs)
            with patch.object(exporter.np, 'load', scoped):
                exporter.export_triple_features(source, root / 'features')
            self.assertEqual(opened, ['shared_prefix/pass_001.npz', 'branch_48/pass_000.npz'])

    def test_future_32_64_continuation_and_old_prefix_values_cannot_change_features(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            exporter.export_triple_features(source, root / 'before')
            PAIR.mutate_confidence(source / 'branch_32/pass_000.npz', 1e20)
            PAIR.mutate_confidence(source / 'branch_64/pass_000.npz', -1e20)
            PAIR.mutate_confidence(source / 'branch_48/pass_001.npz', -1e30)
            (source / 'shared_prefix/pass_000.npz').unlink()
            exporter.export_triple_features(source, root / 'after')
            for stage in ('previous_accepted', 'standard_pass'):
                self.assertEqual(features(root / 'before', stage), features(root / 'after', stage))

    def test_each_allowed_pass_changes_only_its_own_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            exporter.export_triple_features(source, root / 'before')
            PAIR.mutate_confidence(source / 'shared_prefix/pass_001.npz', 27)
            exporter.export_triple_features(source, root / 'prefix')
            self.assertNotEqual(features(root / 'before', 'previous_accepted'), features(root / 'prefix', 'previous_accepted'))
            self.assertEqual(features(root / 'before', 'standard_pass'), features(root / 'prefix', 'standard_pass'))
            PAIR.mutate_confidence(source / 'branch_48/pass_000.npz', 39)
            exporter.export_triple_features(source, root / 'candidate')
            self.assertEqual(features(root / 'prefix', 'previous_accepted'), features(root / 'candidate', 'previous_accepted'))
            self.assertNotEqual(features(root / 'prefix', 'standard_pass'), features(root / 'candidate', 'standard_pass'))

    def test_ledger_redirect_to_unavailable_branch_is_rejected_before_opening_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            ledger = json.loads((source / 'pass_ledger.json').read_text())
            ledger['branch_48'][0]['raw_output'] = 'branch_32/pass_000.npz'
            (source / 'pass_ledger.json').write_text(json.dumps(ledger))
            opened = []
            original = np.load
            def scoped(path, *args, **kwargs):
                opened.append(Path(path).relative_to(source.resolve()).as_posix())
                return original(path, *args, **kwargs)
            with patch.object(exporter.np, 'load', scoped), self.assertRaisesRegex(ValueError, 'allowed raw pass'):
                exporter.export_triple_features(source, root / 'features')
            self.assertEqual(opened, ['shared_prefix/pass_001.npz'])
            self.assertEqual(json.loads((root / 'features/export.json').read_text())['status'], 'failed')

    def test_missing_stage_state_and_tuned_config_fail_with_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            events = [json.loads(line) for line in (source / 'events.jsonl').read_text().splitlines()]
            del events[2]['output_state_id']
            (source / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events))
            with self.assertRaisesRegex(ValueError, 'missing actual state IDs'):
                exporter.export_triple_features(source, root / 'bad-state')
            self.assertEqual(json.loads((root / 'bad-state/export.json').read_text())['status'], 'failed')
            source2 = fixture(root / 'triple2')
            cfg = root / 'tuned.json'
            cfg.write_text(json.dumps({'low_confidence_threshold': .5, 'lower_quantile': .25, 'threshold_tuned': True}))
            with self.assertRaisesRegex(ValueError, 'threshold_tuned=false'):
                exporter.export_triple_features(source2, root / 'bad-config', config=cfg)

    def test_preserves_existing_exports_and_rejects_legacy_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = fixture(root / 'triple')
            output = root / 'features'
            exporter.export_triple_features(source, output)
            before = {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()}
            with self.assertRaises(FileExistsError):
                exporter.export_triple_features(source, output)
            self.assertEqual(before, {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()})
            run = json.loads((source / 'run.json').read_text())
            run['sequence_manifest']['manifest_version'] = '0.1'
            run['sequence_manifest']['lengths'] = [48, 64]
            (source / 'run.json').write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, 'explicit v0.2'):
                exporter.export_triple_features(source, root / 'legacy')

    def test_actual_triple_collector_output_schema_with_cpu_session(self):
        import runpy
        from adaptive_point4d.triple_runner import collect_triple, write_triple_outputs
        fake = runpy.run_path(str(ROOT / 'tests/test_triple_runner.py'))
        spec = fake['manifest']()
        events = []
        collection = collect_triple(fake['FAKES'].FakeSession(), spec, spec.frame_ids, on_event=events.append)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'triple'
            source.mkdir()
            write_triple_outputs(source, collection, spec.frame_ids)
            (source / 'run.json').write_text(json.dumps({'status': 'completed', 'dry_run': False,
                'source_frame_ids': spec.frame_ids, 'sequence_manifest': spec.to_dict(),
                'incoming_state_id': collection.triple.incoming_state_id}))
            (source / 'events.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events))
            result = exporter.export_triple_features(source, root / 'features')
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['incoming_state_id'], collection.prefix.state_id)
            self.assertEqual(result['stages']['standard_pass']['input_state_id'], collection.prefix.state_id)


if __name__ == '__main__':
    unittest.main()
