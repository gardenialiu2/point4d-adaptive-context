from copy import deepcopy
from datetime import datetime, timezone, timedelta
import unittest
from adaptive_point4d.redesign_lifecycle import TASK, REQUIRED_LAUNCH_CHECKS, launch_blockers, guarded_delete


class LifecycleTest(unittest.TestCase):
    def owner(self):
        return {'task':TASK,'account':'test-account','workspace_id':'main','id':'0',
                'uuid':'synthetic-task-uuid','createdAt':'synthetic-time','gpuType':'A100','ip':'192.0.2.1'}

    def test_reused_numeric_id_wrong_host_account_workspace_and_protected_uuid_never_delete(self):
        owner=self.owner(); good={**owner,'status':'RUNNING'}; calls=[]
        for key in ('uuid','createdAt','gpuType','ip','workspace_id'):
            bad={**good,key:'different'}
            with self.assertRaises(ValueError):
                guarded_delete(owner,list_instances=lambda:[bad],delete_instance=calls.append,
                    account='test-account',host_task_tag=TASK,explicit_deletion_confirmation=True)
        for changes in ({'account':'other'},{'host_task_tag':'other'},{'explicit_deletion_confirmation':False}):
            opts={'account':'test-account','host_task_tag':TASK,'explicit_deletion_confirmation':True,**changes}
            with self.assertRaises(ValueError): guarded_delete(owner,list_instances=lambda:[good],delete_instance=calls.append,**opts)
        with self.assertRaises(ValueError):
            guarded_delete({**owner,'uuid':'j06d9c9h'},list_instances=lambda:[{**good,'uuid':'j06d9c9h'}],
                delete_instance=calls.append,account='test-account',host_task_tag=TASK,explicit_deletion_confirmation=True)
        self.assertEqual(calls,[])

    def test_mock_delete_requires_fresh_inventory_and_confirms_uuid_absent(self):
        owner=self.owner();inventory=[{**owner,'status':'RUNNING'}];calls=[]
        def delete(displayed_id): calls.append(displayed_id);inventory.clear();return {'status':'synthetic_deleted'}
        r=guarded_delete(owner,list_instances=lambda:deepcopy(inventory),delete_instance=delete,
                         account='test-account',host_task_tag=TASK,explicit_deletion_confirmation=True)
        self.assertTrue(r['post_delete_absence_verified']);self.assertEqual(calls,['0'])

    def test_false_success_is_not_deletion_evidence(self):
        owner=self.owner()
        with self.assertRaisesRegex(RuntimeError,'not confirmed'):
            guarded_delete(owner,list_instances=lambda:[{**owner,'status':'RUNNING'}],delete_instance=lambda i:{'ok':True},
                account='test-account',host_task_tag=TASK,explicit_deletion_confirmation=True)

    def test_launch_fails_for_any_missing_check_cap_or_reserve(self):
        now=datetime.now(timezone.utc)
        receipt={**dict.fromkeys(REQUIRED_LAUNCH_CHECKS,True),'task':TASK,'spending_cap_usd':10,
                 'forecast_upper_usd':8,'hard_deadline_utc':(now+timedelta(hours=1)).isoformat()}
        self.assertEqual(launch_blockers(receipt,now),[])
        for key in REQUIRED_LAUNCH_CHECKS:
            self.assertIn(key,launch_blockers({**receipt,key:False},now))
        self.assertIn('new_spending_cap_required',launch_blockers({**receipt,'spending_cap_usd':None},now))
        self.assertIn('forecast_exceeds_cap',launch_blockers({**receipt,'forecast_upper_usd':11},now))
        self.assertTrue(launch_blockers({**receipt,'hard_deadline_utc':now.isoformat()},now))


if __name__=='__main__':unittest.main()
