"""Reporting must accept the declared single pass and retain failed coverage."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('requested_report',ROOT/'scripts/summarize_requested_validation.py')
report=importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class RequestedReportTest(unittest.TestCase):
    def test_full_single_pass_aggregates_and_missing_job_stays_incomplete(self):
        declaration=ROOT/'configs/requested-validation-single-pass/declaration.json'
        declared=json.loads(declaration.read_text())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            original=report.ROOT
            report.ROOT=root
            self.addCleanup(setattr,report,'ROOT',original)
            for job in declared['jobs']:
                folder=root/job['output'];folder.mkdir(parents=True)
                second=job['sequence_id']=='ani16_new_'
                runtime=20 if second else 10
                allocated=3 if second else 1
                run={'status':'completed','measurement_eligible':True,
                     'costs':{'runtime_s':runtime,'peak_cuda_allocated_bytes':4*2**30,
                              'peak_cuda_reserved_bytes':6*2**30},
                     'memory_sampling':{'duration_seconds':runtime,
                        'time_average_allocated_bytes':allocated*2**30,
                        'time_average_reserved_bytes':(allocated+1)*2**30},
                     'source_provenance':{'source_revision':'synthetic-fixture','callback_signature':'same-fixture'},
                     'hardware':{'gpu_uuid':'synthetic-gpu'}}
                score={'measured_costs':True,'score':{'n_missing_pred':0,'epe':.03 if second else .01}}
                (folder/'run.json').write_text(json.dumps(run))
                (folder/'score.json').write_text(json.dumps(score))
            def summarize():
                # This fixture isolates aggregation. The real artifact audit
                # has its own file/identity/hash/scoring tests below.
                with contextlib.redirect_stdout(io.StringIO()),patch.object(report,'audit_requested_job',
                        side_effect=lambda root,path,decl,job,*args:{'job_id':job['job_id'],'status':'test_aggregation_fixture'}):
                    report.main(['--declaration',str(declaration),'--outputs',str(root/'report')])
                return json.loads((root/'report/comparison.json').read_text())
            output=summarize()
            self.assertEqual(output['status'],'complete')
            self.assertEqual(output['measured_runs_found'],76)
            self.assertEqual(output['expected_measured_runs'],76)
            self.assertEqual(len(output['comparison']),60)
            self.assertEqual(len(output['artifact_audits']),76)
            row=output['comparison'][0]
            self.assertAlmostEqual(row['epe_m'],.02)
            self.assertEqual(row['runtime_total_video_medians_s'],30)
            self.assertEqual(row['repetitions'],1)
            self.assertEqual(row['measured_video_runs'],2)
            self.assertAlmostEqual(row['average_allocated_gib'],7/3)
            self.assertEqual(row['peak_allocated_gib'],4)
            self.assertTrue(all(v['repetitions']==1 for v in output['per_video']))
            (root/declared['jobs'][0]['output']/'score.json').unlink()
            output=summarize()
            self.assertEqual(output['status'],'incomplete')
            self.assertEqual(output['configs_complete'],37)
            self.assertEqual(len(output['failures']),1)
