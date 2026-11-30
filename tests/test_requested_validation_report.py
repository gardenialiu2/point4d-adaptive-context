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
                runtime=(20 if second else 10)*(1 if job['policy'].startswith('fixed_') else 2)
                allocated=3 if second else 1
                run={'status':'completed','measurement_eligible':True,
                     'costs':{'runtime_s':runtime,'peak_cuda_allocated_bytes':4*2**30,
                              'peak_cuda_reserved_bytes':6*2**30},
                     'memory_sampling':{'duration_seconds':runtime,
                        'time_average_allocated_bytes':allocated*2**30,
                        'time_average_reserved_bytes':(allocated+1)*2**30},
                     'source_provenance':{'source_revision':'synthetic-fixture','callback_signature':'same-fixture'},
                     'hardware':{'gpu_uuid':'synthetic-gpu-1' if second else 'synthetic-gpu-0',
                                 'gpu':'same-synthetic-model','torch_version':'same-synthetic-version'}}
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
            self.assertEqual(row['runtime_total_video_medians_s'],60)
            self.assertEqual(row['repetitions'],1)
            self.assertEqual(row['measured_video_runs'],2)
            self.assertAlmostEqual(row['average_allocated_gib'],7/3)
            self.assertEqual(row['peak_allocated_gib'],4)
            self.assertTrue(all(v['repetitions']==1 for v in output['per_video']))
            self.assertEqual(output['physical_gpu_count'],2)
            self.assertEqual(output['device_map'],{'ani1_new_f':'synthetic-gpu-0','ani16_new_':'synthetic-gpu-1'})
            self.assertTrue(all(v['comparison_eligible'] for v in output['per_video']))
            learned_job=next(j for j in declared['jobs'] if j['policy']=='learned_direct')
            learned=next(v for v in output['per_video'] if v['config_id']==learned_job['config_id'])
            self.assertEqual(learned['runtime_ratio_vs_fixed_48'],2)
            (root/learned_job['output']/'score.json').unlink()
            output=summarize()
            self.assertEqual(output['status'],'incomplete')
            self.assertEqual(output['configs_complete'],37)
            self.assertEqual(len(output['failures']),1)
            baseline=next(j for j in declared['jobs'] if j['policy']=='fixed_48' and j['sequence_id']=='ani1_new_f')
            (root/baseline['output']/'score.json').unlink()
            output=summarize()
            self.assertEqual(output['configs_complete'],0)
            self.assertFalse(output['matched_controls']['ani1_new_f']['fixed_48']['complete'])
            self.assertTrue(all(not v['comparison_eligible'] for v in output['per_video'] if v['sequence_id']=='ani1_new_f'))
            self.assertTrue(all('runtime_ratio_vs_fixed_48' not in v for v in output['per_video'] if v['sequence_id']=='ani1_new_f'))

    def test_one_or_two_matched_video_devices_are_allowed(self):
        source={'source_revision':'same','callback_signature':'same'}
        first={'gpu_uuid':'synthetic-gpu-0','gpu':'same-model','torch_version':'same-version'}
        second={**first,'gpu_uuid':'synthetic-gpu-1'}
        self.assertEqual(report.validate_device_cohort([('a',first,source),('b',first,source)]),
                         {'a':'synthetic-gpu-0','b':'synthetic-gpu-0'})
        self.assertEqual(report.validate_device_cohort([('a',first,source),('b',second,source)]),
                         {'a':'synthetic-gpu-0','b':'synthetic-gpu-1'})

    def test_device_switch_source_software_and_third_device_are_rejected(self):
        source={'source_revision':'same','callback_signature':'same'}
        first={'gpu_uuid':'synthetic-gpu-0','gpu':'same-model','torch_version':'same-version'}
        second={**first,'gpu_uuid':'synthetic-gpu-1'}
        with self.assertRaisesRegex(ValueError,'changed within'):
            report.validate_device_cohort([('a',first,source),('a',second,source)])
        with self.assertRaisesRegex(ValueError,'hardware/software'):
            report.validate_device_cohort([('a',first,source),('b',{**second,'torch_version':'changed'},source)])
        with self.assertRaisesRegex(ValueError,'source/callback'):
            report.validate_device_cohort([('a',first,source),('b',second,{**source,'callback_signature':'changed'})])
        with self.assertRaisesRegex(ValueError,'two video-shard GPUs'):
            report.validate_device_cohort([('a',first,source),('b',second,source),
                                          ('c',{**first,'gpu_uuid':'synthetic-gpu-2'},source)])

    def test_declared_parallel_shards_require_distinct_physical_devices(self):
        declared={'parallel_execution':{'enabled':True,'gpu_count':2,'strategy':'one_video_per_gpu',
                                       'video_assignment':{'a':0,'b':1}},
                  'jobs':[{'sequence_id':'a','gpu_index':0},{'sequence_id':'b','gpu_index':1}]}
        report.validate_parallel_assignment(declared,{'a':'synthetic-gpu-0','b':'synthetic-gpu-1'})
        with self.assertRaisesRegex(ValueError,'same physical GPU'):
            report.validate_parallel_assignment(declared,{'a':'synthetic-gpu-0','b':'synthetic-gpu-0'})
        declared['jobs'][0]['gpu_index']=1
        with self.assertRaisesRegex(ValueError,'GPU index differs'):
            report.validate_parallel_assignment(declared,{'a':'synthetic-gpu-0','b':'synthetic-gpu-1'})
