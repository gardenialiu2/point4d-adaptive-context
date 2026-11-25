#!/usr/bin/env python3
"""Execute a declared single-pass worker with mandatory off-host backups.

This deliberately does not rent or delete infrastructure. An always-on cloud
supervisor must own backup receipt delivery and deletion before GPU launch.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.collection_backup import atomic_json, digest, verify_bundle, wait_for_backup

SPEC = importlib.util.spec_from_file_location('single_pass_driver', ROOT / 'scripts/parallel_scheduler_grid.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def verify_jobs(data, scene, freeze=None):
    if data.get('kind') != 'single_pass_jobs_v1' or data.get('split') not in ('val', 'test'):
        raise ValueError('Explicit single-pass job declaration required')
    workers = [w for w in data['workers'] if w['sequence_id'] == scene]
    if len(workers) != 1:
        raise ValueError('Exactly one declared worker must match the video')
    jobs = workers[0]['jobs']
    if not jobs or jobs[0]['config_id'] != 'fixed_48':
        raise ValueError('One fixed48 reference must run before candidates')
    if len({j['config_id'] for j in jobs}) != len(jobs):
        raise ValueError('Automatic repetitions are forbidden')
    for job in jobs:
        argv = job['run_argv']
        if (job['sequence_id'] != scene or job['repeat_id'] != 0
                or argv[argv.index('--repeat-id') + 1] != '0'
                or Path(argv[argv.index('--measurement-protocol') + 1]).name != 'policy_measurement_single_pass.json'):
            raise ValueError('Job differs from one-pass zero-warmup protocol')
    if data['split'] == 'test':
        if not freeze or freeze.get('kind') != 'single_pass_validation_freeze_v1':
            raise ValueError('Test requires a frozen validation selection')
        primary = freeze['selections'][0]['chosen_config_id']
        if not primary or {j['config_id'] for j in jobs} != {'fixed_48', primary}:
            raise ValueError('Test can run only frozen primary and fixed48')
        if freeze.get('test_data_used') is not False or not freeze.get('all_budgets_frozen_before_any_test'):
            raise ValueError('Validation-only freeze required before any test')
    return jobs


def execute(jobs, receipts, spool, upstream, checkpoint, status):
    failures = []
    for index, job in enumerate(jobs):
        folder = Path(receipts) / ('task-%03d' % index)
        atomic_json(status, {'phase': 'single_pass_running', 'job': index, 'total_jobs': len(jobs)})
        try:
            DRIVER.execute_with_backup_recovery([job], folder, spool, upstream, checkpoint, status)
        except Exception:
            note_path = folder / 'job-000.json'
            note = json.loads(note_path.read_text()) if note_path.exists() else {}
            # Retain an actual failed candidate and continue; never retry it.
            # Reference/transport/preflight failures cannot justify selection.
            if (job['config_id'] == 'fixed_48' or note.get('job') != job
                    or note.get('status') != 'failed' or not note.get('backup_ack')):
                raise
            failures.append({'config_id': job['config_id'], 'sequence_id': job['sequence_id'],
                             'error': note.get('error')})
    atomic_json(status, {'phase': 'single_pass_worker_complete_backed_up', 'failed_candidates': failures,
                         'measurements_attempted': len(jobs), 'automatic_repeats': 0})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('jobs', 'receipts', 'backup-spool', 'upstream-root', 'checkpoint', 'status'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--freeze', type=Path)
    p.add_argument('--freeze-backup', type=Path, help='Ready receipt for a verified off-host freeze bundle')
    args = p.parse_args()
    data = json.loads(args.jobs.read_text())
    freeze = json.loads(args.freeze.read_text()) if args.freeze else None
    if data['split'] == 'test':
        if not args.freeze_backup or not args.freeze:
            raise ValueError('Test requires the off-host freeze backup receipt')
        receipt = json.loads(args.freeze_backup.read_text())
        manifest = verify_bundle(receipt['archive'], receipt['sha256'])
        if manifest['files']['boundary/frozen-settings.json']['sha256'] != digest(args.freeze):
            raise ValueError('Backed-up frozen setting differs')
        wait_for_backup(receipt, args.backup_spool, 60)
    jobs = verify_jobs(data, args.scene, freeze)
    args.status.parent.mkdir(parents=True, exist_ok=True)
    execute(jobs, args.receipts, args.backup_spool, args.upstream_root, args.checkpoint, args.status)


if __name__ == '__main__':
    main()
