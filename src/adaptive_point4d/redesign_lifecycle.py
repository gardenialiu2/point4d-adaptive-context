"""Fail-closed launch/deletion guards; transport and durable watchdog are external.

Passing these guards alone does not prove a working autonomous controller.
No credentials, HTTP mutations, instance creation, or deletion occur here.
"""
from datetime import datetime, timezone
import math

TASK = 'point4d-redesign-20261129'
PROTECTED_UUIDS = {'j06d9c9h'}
REQUIRED_LAUNCH_CHECKS = (
    'cohorts_frozen', 'source_inputs_revalidated', 'vivian_collection_contract_frozen',
    'cpu_tests_passed', 'source_checkpoint_verified', 'task_host_backup_roundtrip_verified',
    'autonomous_backup_verified', 'autonomous_watchdog_verified',
    'exact_instance_deletion_tested', 'controller_survives_laptop_disconnect',
)


def launch_blockers(receipt, now=None):
    now = now or datetime.now(timezone.utc)
    missing = [key for key in REQUIRED_LAUNCH_CHECKS if receipt.get(key) is not True]
    cap = receipt.get('spending_cap_usd')
    forecast = receipt.get('forecast_upper_usd')
    if type(cap) not in (int,float) or not math.isfinite(cap) or cap <= 0:
        missing.append('new_spending_cap_required')
    if type(forecast) not in (int,float) or not math.isfinite(forecast) or forecast <= 0:
        missing.append('concrete_forecast_required')
    elif type(cap) in (int,float) and forecast > cap:
        missing.append('forecast_exceeds_cap')
    try:
        deadline = datetime.fromisoformat(receipt['hard_deadline_utc'])
        if deadline.tzinfo is None or (deadline - now).total_seconds() < 900:
            missing.append('deadline_missing_deletion_reserve')
    except (KeyError,ValueError,TypeError):
        missing.append('hard_deadline_required')
    if receipt.get('task') != TASK: missing.append('wrong_task')
    return missing


def validate_owned_instance(owner, inventory, *, account, host_task_tag):
    if owner.get('task') != TASK or host_task_tag != TASK:
        raise ValueError('host/task ownership is unverified')
    if owner.get('account') != account or not account:
        raise ValueError('account ownership differs')
    if not owner.get('uuid') or owner['uuid'] in PROTECTED_UUIDS:
        raise ValueError('protected or missing immutable instance UUID')
    matches = [r for r in inventory if r.get('workspace_id') == owner.get('workspace_id')
               and str(r.get('id')) == str(owner.get('id'))]
    if len(matches) != 1: raise ValueError('exact instance absent or ambiguous')
    actual = matches[0]
    for key in ('uuid','createdAt','gpuType','ip'):
        if not owner.get(key) or owner[key] != actual.get(key):
            raise ValueError('instance identity differs: '+key)
    if actual.get('status') != 'RUNNING': raise ValueError('instance is not running')
    return actual


def guarded_delete(owner, *, list_instances, delete_instance, account, host_task_tag,
                   explicit_deletion_confirmation):
    if explicit_deletion_confirmation is not True:
        raise ValueError('explicit task-resource deletion confirmation required')
    actual = validate_owned_instance(owner, list_instances(), account=account, host_task_tag=host_task_tag)
    result = delete_instance(str(actual['id']))
    remaining = list_instances()
    if any(r.get('uuid') == owner['uuid'] for r in remaining):
        raise RuntimeError('deletion not confirmed by inventory; controller must retry exact UUID checks')
    return {'task':TASK,'deleted_uuid':owner['uuid'],'displayed_id':str(actual['id']),
            'workspace_id':owner['workspace_id'],'post_delete_absence_verified':True,'response':result}
