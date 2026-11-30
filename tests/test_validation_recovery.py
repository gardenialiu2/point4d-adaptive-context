import tempfile
from pathlib import Path
import unittest
from adaptive_point4d.validation_recovery import TASK,bundle_outputs,verify_bundle,snapshot_then_delete


class RecoveryTest(unittest.TestCase):
    def owner(self):return {'task':TASK,'id':'2','uuid':'synthetic-new-task','creation_recorded':True,
                            'protected_preexisting_uuids':['other-project']}

    def test_byte_hash_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);o=p/'output';o.mkdir();(o/'failed.json').write_text('{"failed":true}\n')
            receipt=bundle_outputs(o,p/'bundle.tar.gz');self.assertTrue(verify_bundle(p/'bundle.tar.gz',receipt))
            (p/'bundle.tar.gz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):verify_bundle(p/'bundle.tar.gz',receipt)

    def test_backup_ready_before_exact_owned_delete_and_absence_ack(self):
        owner=self.owner();events=[];rows={'2':{'uuid':owner['uuid']}};snap=[]
        name=TASK+'-'+owner['uuid']+'-checkpoint'
        def request(path,data=None):
            events.append(path)
            if path=='/instances/list':return rows.copy()
            if path=='/snapshots/create':snap.append({'id':'synthetic-backup','name':name,'status':'READY'});return {}
            if path=='/snapshots/list':return snap.copy()
            if path=='/instances/2/delete':rows.clear();return {}
            raise AssertionError(path)
        r=snapshot_then_delete(owner,request,confirmation=True,checkpoint_name=name,wait=lambda s:None)
        self.assertIn('deleted',r['status'])
        self.assertLess(events.index('/snapshots/list'),events.index('/instances/2/delete'))

    def test_reused_id_protected_uuid_and_failed_backup_never_delete(self):
        for owner,rows in [(self.owner(),{'2':{'uuid':'other-project'}}),
            ({**self.owner(),'uuid':'other-project'},{'2':{'uuid':'other-project'}})]:
            mutations=[]
            def request(path,data=None):
                if data is not None:mutations.append(path)
                return rows
            with self.assertRaises(ValueError):snapshot_then_delete(owner,request,confirmation=True,checkpoint_name=TASK+'-'+owner['uuid']+'-x')
            self.assertEqual(mutations,[])
        owner=self.owner();mutations=[];clock=[0]
        def request(path,data=None):
            if data is not None:mutations.append(path)
            return {'2':{'uuid':owner['uuid']}} if path=='/instances/list' else []
        def now():clock[0]+=1;return clock[0]
        with self.assertRaises(TimeoutError):snapshot_then_delete(owner,request,confirmation=True,
            checkpoint_name=TASK+'-'+owner['uuid']+'-x',monotonic=now,wait=lambda s:None,timeout=2)
        self.assertFalse(any('/delete' in m for m in mutations))

    def test_missing_approval_does_not_even_read_inventory(self):
        def request(*args):raise AssertionError('approval must precede all API calls')
        with self.assertRaisesRegex(ValueError,'approval'):
            snapshot_then_delete(self.owner(),request,confirmation=False,checkpoint_name='unused')

    def test_id_reuse_after_snapshot_list_refuses_snapshot_mutation(self):
        owner=self.owner();rows={'2':{'uuid':owner['uuid']}};mutations=[]
        def request(path,data=None):
            if data is not None:mutations.append(path)
            if path=='/instances/list':return {key:dict(row) for key,row in rows.items()}
            if path=='/snapshots/list':rows['2']['uuid']='other-project';return []
            raise AssertionError(path)
        with self.assertRaisesRegex(ValueError,'reused'):
            snapshot_then_delete(owner,request,confirmation=True,
                checkpoint_name=TASK+'-'+owner['uuid']+'-x')
        self.assertEqual(mutations,[])

    def test_task_uuid_at_other_numeric_id_is_not_treated_as_absent(self):
        owner=self.owner()
        def request(path,data=None):return {'7':{'uuid':owner['uuid']}}
        with self.assertRaisesRegex(ValueError,'moved'):
            snapshot_then_delete(owner,request,confirmation=True,
                checkpoint_name=TASK+'-'+owner['uuid']+'-x')

    def test_known_preexisting_uuids_are_protected_even_if_owner_list_omits_them(self):
        for uuid in ('j06d9c9h','9vit2oji'):
            owner={**self.owner(),'uuid':uuid,'protected_preexisting_uuids':[]}
            def request(path,data=None):return {'2':{'uuid':uuid}}
            with self.subTest(uuid=uuid), self.assertRaisesRegex(ValueError,'preexisting'):
                snapshot_then_delete(owner,request,confirmation=True,
                    checkpoint_name=TASK+'-'+uuid+'-x')
