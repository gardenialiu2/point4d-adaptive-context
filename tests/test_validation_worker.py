"""CPU-only lifecycle failure checks. These do not verify a live Thunder host."""
import importlib.util
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('validation_worker',ROOT/'scripts/run_validation_worker.py')
worker=importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class WorkerTest(unittest.TestCase):
    def owner(self):
        return {'task':worker.TASK,'id':'2','uuid':'synthetic-task','creation_recorded':True,
                'protected_preexisting_uuids':['j06d9c9h','9vit2oji'],
                'validation_sweep_approved':True,'delete_after_backup_approved':True,
                'off_host_roundtrip_verified':True,'created_epoch':1000,
                'deadline_epoch':100000,'hourly_usd':2,'spending_cap_usd':5,'storage_reserve_usd':1}

    def test_budget_bounds_deadline_and_requires_real_remaining_reserve(self):
        owner=self.owner()
        self.assertEqual(worker.execution_deadline(owner,1001),8200)
        owner['deadline_epoch']=7000
        self.assertEqual(worker.execution_deadline(owner,1001),7000)
        with self.assertRaisesRegex(ValueError,'one-hour'):
            worker.execution_deadline(owner,4000)
        for key in ('validation_sweep_approved','delete_after_backup_approved','off_host_roundtrip_verified'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                worker.execution_deadline({**self.owner(),key:False},1001)
        with self.assertRaisesRegex(ValueError,'finite'):
            worker.execution_deadline({**self.owner(),'hourly_usd':float('nan')},1001)

    def test_full_guest_disk_still_reaches_ready_snapshot_before_delete(self):
        owner=self.owner();events=[];rows={'2':{'uuid':owner['uuid']}};snapshots=[]
        def request(path,data=None):
            events.append(path)
            if path=='/instances/list':return rows.copy()
            if path=='/snapshots/list':return snapshots.copy()
            if path=='/snapshots/create':
                snapshots.append({'id':'synthetic-backup','name':data['name'],'status':'READY'})
                return {}
            if path=='/instances/2/delete':rows.clear();return {}
            raise AssertionError(path)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            # Both result journaling and archive creation fail independently.
            with mock.patch.object(worker,'write',side_effect=OSError('disk full')), \
                 mock.patch.object(worker,'bundle_outputs',side_effect=OSError('disk full')), \
                 mock.patch.object(worker.subprocess,'run',side_effect=OSError('disk full')), \
                 mock.patch.object(worker.sys,'stderr',io.StringIO()):
                result=worker.recover(owner,request,root/'outputs',root/'recovery',{},root/'state.json',['unused'])
        self.assertIn('deleted',result['status'])
        self.assertLess(events.index('/snapshots/create'),events.index('/instances/2/delete'))
        self.assertLess(events.index('/snapshots/list'),events.index('/instances/2/delete'))

    def test_recovery_retry_keeps_same_checkpoint_name_and_respects_failed_backup(self):
        owner=self.owner();names=[]
        def snapshot(*args,**kwargs):
            names.append(kwargs['checkpoint_name'])
            if len(names)==1:raise TimeoutError('snapshot not yet READY; no delete')
            return {'status':'synthetic-test-completed'}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'outputs').mkdir()
            with mock.patch.object(worker,'snapshot_then_delete',side_effect=snapshot), \
                 mock.patch.object(worker.subprocess,'run',return_value=mock.Mock(returncode=0)), \
                 mock.patch.object(worker.time,'sleep') as wait:
                worker.recover(owner,None,root/'outputs',root/'recovery',{},root/'state.json',['unused'])
        self.assertEqual(len(names),2)
        self.assertEqual(names[0],names[1])
        wait.assert_called_once_with(30)

    def test_child_termination_uses_group_and_escalates_after_grace(self):
        child=mock.Mock(pid=1234)
        child.poll.return_value=None
        child.wait.side_effect=[subprocess.TimeoutExpired('synthetic',30),-9]
        with mock.patch.object(worker.os,'killpg') as kill:
            worker.terminate_child(child)
        self.assertEqual(kill.call_args_list,[mock.call(1234,signal.SIGTERM),mock.call(1234,signal.SIGKILL)])
        child=mock.Mock(pid=1234);child.poll.return_value=None
        with mock.patch.object(worker.os,'killpg',side_effect=ProcessLookupError):
            worker.terminate_child(child)  # Exit race cannot abort recovery.

    def test_running_job_stops_at_reserve_boundary_before_scoring_then_recovers(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);owner=root/'owner.json';owner.write_text(json.dumps(self.owner()))
            token=root/'synthetic-test-token';token.write_text('not-a-real-credential')
            declaration=root/'declaration.json'
            declaration.write_text(json.dumps({'jobs':[{'job_id':'synthetic-job','output':'outputs/job',
                'run_argv':['synthetic-command'],'score_argv':['must-not-score']}]}))
            child=mock.Mock(pid=1234,returncode=-15)
            child.poll.return_value=None
            child.wait.return_value=-15
            response=mock.MagicMock()
            response.__enter__.return_value=io.StringIO(json.dumps({'2':{'uuid':'synthetic-task'}}))
            argv=['worker','--owner',str(owner),'--api-token-file',str(token),
                  '--declaration',str(declaration),'--outputs',str(root/'outputs')]
            clock=[1001]
            def advance_clock(seconds):clock[0]=5000
            with mock.patch.object(worker,'ROOT',root), \
                 mock.patch.object(worker.sys,'argv',argv), \
                 mock.patch.object(Path,'is_relative_to',return_value=True) as ram_check, \
                 mock.patch.object(worker.urllib.request,'urlopen',return_value=response), \
                 mock.patch.object(worker.time,'time',side_effect=lambda:clock[0]), \
                 mock.patch.object(worker.time,'sleep',side_effect=advance_clock), \
                 mock.patch.object(worker.subprocess,'Popen',return_value=child), \
                 mock.patch.object(worker.subprocess,'run') as score, \
                 mock.patch.object(worker.os,'killpg') as kill, \
                 mock.patch.object(worker,'validate_host_preparation',return_value={'status':'synthetic-verified'}), \
                 mock.patch.object(worker,'recover') as recover:
                worker.main()
            ram_check.assert_any_call('/dev/shm')
            self.assertFalse(token.exists())
            score.assert_not_called()
            kill.assert_called_with(1234,signal.SIGTERM)
            saved_state=recover.call_args.args[4]
            self.assertEqual(saved_state['status'],'tracking_stopped_for_backup_deadline')
            self.assertEqual(saved_state['jobs'][0]['status'],'failed')

    def host_prep_fixture(self,root):
        declaration=root/'configs/frozen/declaration.json';declaration.parent.mkdir(parents=True)
        videos=[];verified=[]
        for name in ('synthetic-a','synthetic-b'):
            hashes={key:hashlib.sha256((name+key).encode()).hexdigest() for key in
                ('annotation_sha256','processed_images_sha256','query_uv_sha256','query_ids_sha256')}
            folder=declaration.parent/'inputs'/name;folder.mkdir(parents=True)
            runner=folder/'runner_manifest.json'
            runner.write_text(json.dumps({'sequence_id':name,'split':'val','input_bridge':hashes}))
            videos.append({'sequence_id':name,'frame_count':10,'query_count':2,
                'artifacts':{'runner_manifest.json':{'sha256':hashlib.sha256(runner.read_bytes()).hexdigest()}}})
            verified.append({'sequence_id':name,'frame_count':10,'query_count':2,**hashes})
        declared={'videos':videos,'jobs':[]};declaration.write_text(json.dumps(declared))
        receipt={'status':'verified','tracking_started':False,
            'checkpoint':{'sha256':worker.PINNED_CHECKPOINT_SHA256},'verified_inputs':verified}
        path=root/'outputs/validation-host-prep/receipt.json';path.parent.mkdir(parents=True)
        path.write_text(json.dumps(receipt))
        return declaration,declared,path,receipt

    def test_host_preparation_binds_current_video_and_frozen_input_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);declaration,declared,path,receipt=self.host_prep_fixture(root)
            result=worker.validate_host_preparation(root,declaration,declared)
            self.assertEqual(result['sequences'],['synthetic-a','synthetic-b'])
            # Declaration ordering is irrelevant, including baseline-first jobs.
            declared['videos'].reverse()
            self.assertEqual(worker.validate_host_preparation(root,declaration,declared),result)
            mutations=[{'status':'failed'},{'tracking_started':True},
                {'checkpoint':{'sha256':'wrong'}},
                {'verified_inputs':[receipt['verified_inputs'][0]]},
                {'verified_inputs':[receipt['verified_inputs'][0]]*2}]
            wrong_hash=json.loads(json.dumps(receipt))
            wrong_hash['verified_inputs'][0]['processed_images_sha256']='wrong'
            mutations.append(wrong_hash)
            for mutation in mutations:
                with self.subTest(mutation=list(mutation)):
                    path.write_text(json.dumps({**receipt,**mutation}))
                    with self.assertRaises(ValueError):worker.validate_host_preparation(root,declaration,declared)
            path.write_text(json.dumps(receipt))
            runner=declaration.parent/'inputs/synthetic-a/runner_manifest.json'
            runner.write_text(runner.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'artifact changed'):
                worker.validate_host_preparation(root,declaration,declared)

    def test_missing_or_failed_prep_receipt_refuses_tracking_and_enters_recovery(self):
        for missing in (True,False):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);owner=root/'owner.json';owner.write_text(json.dumps(self.owner()))
                token=root/'synthetic-test-token';token.write_text('not-a-real-credential')
                declaration,declared,path,receipt=self.host_prep_fixture(root)
                declared['jobs']=[{'job_id':'must-not-start','run_argv':['must-not-start']}]
                declaration.write_text(json.dumps(declared))
                if missing:path.unlink()
                else:path.write_text(json.dumps({**receipt,'status':'failed'}))
                response=mock.MagicMock()
                response.__enter__.return_value=io.StringIO(json.dumps({'2':{'uuid':'synthetic-task'}}))
                argv=['worker','--owner',str(owner),'--api-token-file',str(token),
                    '--declaration',str(declaration),'--outputs',str(root/'outputs')]
                with mock.patch.object(worker,'ROOT',root), \
                     mock.patch.object(worker.sys,'argv',argv), \
                     mock.patch.object(Path,'is_relative_to',return_value=True), \
                     mock.patch.object(worker.urllib.request,'urlopen',return_value=response), \
                     mock.patch.object(worker.time,'time',return_value=1001), \
                     mock.patch.object(worker.subprocess,'Popen') as launch, \
                     mock.patch.object(worker,'recover') as recover:
                    worker.main()
                launch.assert_not_called()
                state=recover.call_args.args[4]
                self.assertEqual(state['status'],'worker_failed')
                self.assertEqual(state['jobs'],[])

    def test_parallel_queues_overlap_with_gpu_isolation_and_serial_baselines_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);outputs=root/'outputs';outputs.mkdir();events=root/'events.jsonl'
            script=("import json,os,sys,time; "
                "p=sys.argv[1];name=sys.argv[2];gpu=os.environ['CUDA_VISIBLE_DEVICES']; "
                "f=open(p,'a');f.write(json.dumps({'job':name,'gpu':gpu,'event':'start','time':time.monotonic()})+'\\n');f.close(); "
                "time.sleep(.15); "
                "f=open(p,'a');f.write(json.dumps({'job':name,'gpu':gpu,'event':'end','time':time.monotonic()})+'\\n');f.close()")
            jobs=[]
            # Deliberately present learned jobs before the two references.
            for policy in ('learned_direct','fixed_64','fixed_48'):
                for gpu in (0,1):
                    name=f'{gpu}-{policy}'
                    jobs.append({'job_id':name,'gpu_index':gpu,'policy':policy,'output':'outputs/'+name,
                        'run_argv':[sys.executable,'-c',script,str(events),name],
                        'score_argv':[sys.executable,'-c','pass']})
            now=time.time();owner={**self.owner(),'created_epoch':now-1,'deadline_epoch':now+7200,
                'spending_cap_usd':15,'hourly_usd':2.24}
            state={'status':'running','jobs':[]};real_sleep=time.sleep
            with mock.patch.object(worker,'ROOT',root), \
                 mock.patch.object(worker.time,'sleep',side_effect=lambda seconds:real_sleep(.01)):
                worker.execute_jobs({'jobs':jobs},owner,outputs,state,outputs/'supervisor.json')
            self.assertEqual(state['status'],'all_jobs_attempted')
            self.assertEqual(len(state['jobs']),6)
            self.assertTrue(all(job['status']=='completed' for job in state['jobs']))
            records=[json.loads(line) for line in events.read_text().splitlines()]
            intervals={}
            for row in records:
                self.assertTrue(row['job'].startswith(row['gpu']+'-'))
                intervals.setdefault(row['job'],{})[row['event']]=row['time']
            for gpu in (0,1):
                starts=[row['job'] for row in records if row['gpu']==str(gpu) and row['event']=='start']
                self.assertEqual(starts,[f'{gpu}-fixed_48',f'{gpu}-fixed_64',f'{gpu}-learned_direct'])
                for before,after in zip(starts,starts[1:]):
                    self.assertLessEqual(intervals[before]['end'],intervals[after]['start'])
            self.assertLess(max(intervals[f'{gpu}-fixed_48']['start'] for gpu in (0,1)),
                            min(intervals[f'{gpu}-fixed_48']['end'] for gpu in (0,1)))

    def test_parallel_deadline_stops_both_active_groups_before_returning(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);outputs=root/'outputs';outputs.mkdir()
            jobs=[{'job_id':str(gpu),'gpu_index':gpu,'output':'outputs/job-'+str(gpu),
                'run_argv':['synthetic-run'],'score_argv':['must-not-score']} for gpu in (0,1)]
            clock=[1001];children=[]
            def start(*args,**kwargs):
                child=mock.Mock(pid=1234+len(children),returncode=-15)
                child.poll.return_value=None;child.wait.return_value=-15
                children.append(child);return child
            def advance(seconds):clock[0]=5000
            state={'status':'running','jobs':[]}
            with mock.patch.object(worker,'ROOT',root), \
                 mock.patch.object(worker.time,'time',side_effect=lambda:clock[0]), \
                 mock.patch.object(worker.time,'sleep',side_effect=advance), \
                 mock.patch.object(worker.subprocess,'Popen',side_effect=start) as launch, \
                 mock.patch.object(worker.os,'killpg') as kill:
                worker.execute_jobs({'jobs':jobs},{**self.owner(),'deadline_epoch':8200},outputs,state,outputs/'supervisor.json')
            self.assertEqual(launch.call_count,2)
            self.assertEqual(state['status'],'tracking_stopped_for_backup_deadline')
            self.assertEqual(len(state['jobs']),2)
            self.assertEqual({job['gpu_index'] for job in state['jobs']},{0,1})
            self.assertTrue(all(job['status']=='failed' for job in state['jobs']))
            self.assertEqual(kill.call_args_list,[mock.call(1234,signal.SIGTERM),mock.call(1235,signal.SIGTERM)])

    def test_journal_failure_on_one_gpu_still_stops_the_other_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);outputs=root/'outputs';outputs.mkdir()
            jobs=[{'job_id':str(gpu),'gpu_index':gpu,'output':'outputs/job-'+str(gpu),
                'run_argv':['synthetic-run'],'score_argv':['synthetic-score']} for gpu in (0,1)]
            run0=mock.Mock(pid=1234,returncode=0);run0.poll.return_value=0
            run1=mock.Mock(pid=1235,returncode=-15);run1.poll.return_value=None
            score0=mock.Mock(pid=1236,returncode=0);score0.poll.return_value=0
            writes=[0]
            def disk_fills(path,payload):
                writes[0]+=1
                if writes[0]>1:raise OSError('disk full')
            state={'status':'running','jobs':[]}
            with mock.patch.object(worker,'ROOT',root), \
                 mock.patch.object(worker.time,'time',return_value=1001), \
                 mock.patch.object(worker.time,'sleep'), \
                 mock.patch.object(worker.subprocess,'Popen',side_effect=[run0,run1,score0]), \
                 mock.patch.object(worker.os,'killpg') as kill, \
                 mock.patch.object(worker,'write',side_effect=disk_fills), \
                 mock.patch.object(worker.sys,'stderr',io.StringIO()):
                with self.assertRaisesRegex(OSError,'disk full'):
                    worker.execute_jobs({'jobs':jobs},{**self.owner(),'deadline_epoch':8200},outputs,state,outputs/'supervisor.json')
            kill.assert_called_once_with(1235,signal.SIGTERM)
            self.assertEqual({row['gpu_index'] for row in state['jobs']},{0,1})

    def test_same_video_cannot_move_between_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);outputs=root/'outputs';outputs.mkdir()
            jobs=[{'job_id':str(gpu),'sequence_id':'same-video','gpu_index':gpu,
                'output':'outputs/job-'+str(gpu)} for gpu in (0,1)]
            with mock.patch.object(worker,'ROOT',root), self.assertRaisesRegex(ValueError,'cannot be split'):
                worker.execute_jobs({'jobs':jobs},self.owner(),outputs,{'jobs':[]},outputs/'state.json')
