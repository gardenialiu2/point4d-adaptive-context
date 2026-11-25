#!/usr/bin/env python3
"""Audit saved validation runs and freeze only missing single-pass GPU jobs."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.collection_backup import atomic_json, digest
from adaptive_point4d.single_pass_evaluation import audit_backups, choose_saved, select_single_pass


def _replace(argv, key, value):
    argv[argv.index(key) + 1] = str(value)


def plan_resume(inventory, frozen, study, remote_root='/home/ubuntu/validation-task'):
    configs = [c['config_id'] for c in frozen['configs'] if c['config_id'] != 'fixed_48']
    families = {}
    for row in study['sequences']:
        families.setdefault(row['scene_family_id'], set()).add(row['split'])
    if any(len(splits) != 1 for splits in families.values()):
        raise ValueError('Scene families cross train/validation/test splits')
    sequences = sorted(r['sequence_id'] for r in study['sequences'] if r['split'] == 'val')
    if len(configs) != 20 or len(set(configs)) != 20 or len(sequences) != 2:
        raise ValueError('Expected exact20 settings and two validation videos')
    cohort = {}
    for entry in study['sequences']:
        if entry['split'] == 'val' and 'runner_manifest' in entry:
            cohort[entry['sequence_id']] = {'scene_family_id': entry['scene_family_id'], 'input_hashes': {
                'input_manifest': entry['runner_manifest']['sha256'],
                'sequence_manifest': entry['sequence_manifest']['sha256'],
                'ground_truth': entry['ground_truth']['sha256']}}
    for row in inventory['records']:
        expected = cohort.get(row['sequence_id'])
        if expected is None or any(row[k] != value for k, value in expected.items()):
            raise ValueError('Saved input/family/GT differs from the frozen validation study')
    selected, missing = choose_saved(inventory['records'], configs, sequences)
    return {'kind': 'single_pass_resume_plan_v1', 'protocol_amended_before_test': True,
            'test_data_used': False, 'training_performed': False,
            'config_ids': configs, 'sequence_ids': sequences, 'cohort': cohort, 'selected_saved_pairs': selected,
            'saved_pair_choice': 'earliest started successful audited run with a matching fixed48 reference; never lowest error/time',
            'missing_pairs': missing, 'remote_root': remote_root,
            'new_measurement_protocol': json.loads((ROOT / 'configs/policy_measurement_single_pass.json').read_text()),
            'new_reference_videos': sorted({r['sequence_id'] for r in missing}),
            'new_validation_runs': len(missing) + len({r['sequence_id'] for r in missing}),
            'final_test_runs_if_primary_eligible': 6, 'automatic_repeats': 0,
            'full_video_warmups_for_new_runs': 0,
            'retained_failed_attempts': inventory['failed_attempts']}


def missing_jobs(resume, old_jobs):
    """One worker per video; one new cold fixed48 reference is shared on that worker."""
    lookup = {(j['config_id'], j['sequence_id']): j for j in old_jobs if j['repeat_id'] == 0}
    root = Path(resume['remote_root'])
    groups = []
    for scene in resume['new_reference_videos']:
        names = ['fixed_48'] + sorted(r['config_id'] for r in resume['missing_pairs'] if r['sequence_id'] == scene)
        jobs = []
        for name in names:
            job = copy.deepcopy(lookup[(name, scene)])
            output = root / 'runs/single-pass/validation' / scene / name
            job.update(repeat_id=0, run_dir=str(output), score_path=str(output / 'score.json'))
            for key, value in [('--measurement-protocol', root / 'repo/configs/policy_measurement_single_pass.json'),
                               ('--repeat-id', 0), ('--seed', 0), ('--output', output)]:
                _replace(job['run_argv'], key, value)
            _replace(job['score_argv'], '--result', output / 'chunk_result.json')
            _replace(job['score_argv'], '--out', output / 'score.json')
            jobs.append(job)
        groups.append({'sequence_id': scene, 'same_physical_gpu_required_within_worker': True,
                       'warmup_runs': 0, 'jobs': jobs})
    return groups


def test_jobs(resume, freeze, progress, frozen):
    if (freeze.get('kind') != 'single_pass_validation_freeze_v1' or freeze.get('test_data_used') is not False
            or freeze.get('all_budgets_frozen_before_any_test') is not True):
        raise ValueError('All validation budgets must be frozen before preparing test execution')
    primary = freeze['selections'][0]['chosen_config_id']
    if primary not in resume['config_ids']:
        raise ValueError('No eligible frozen primary setting; do not invent a test policy')
    expected = {'dancingroom1_3rd2', 'seminar_g110_0315_ego1', 'ani12_new_f'}
    if (progress.get('status') != 'ready' or progress.get('split') != 'test'
            or {s['sequence_id'] for s in progress['prepared']} != expected):
        raise ValueError('All three original full test videos are required')
    root = Path(resume['remote_root'])
    configs = {c['config_id']: c for c in frozen['configs']}
    workers = []
    for scene in progress['prepared']:
        if bool(scene['diagnostic_only']) != (scene['sequence_id'] == 'ani12_new_f'):
            raise ValueError('Original diagnostic designation must remain unchanged')
        jobs = []
        for name in ('fixed_48', primary):
            policy = configs[name]['effective_config']['policy_name']
            policy_path = root / 'repo' / ('configs/policy_defaults.json' if name == 'fixed_48'
                                          else 'scheduler-validation-grid/' + name + '/policy.json')
            output = root / 'runs/single-pass/test' / scene['sequence_id'] / name
            jobs.append({'config_id': name, 'sequence_id': scene['sequence_id'], 'repeat_id': 0,
                         'diagnostic_only': scene['diagnostic_only'], 'run_dir': str(output),
                         'score_path': str(output / 'score.json'),
                         'run_argv': ['scripts/run_policy.py', '--manifest', scene['runner_manifest'],
                                      '--sequence-manifest', scene['sequence_manifest'], '--policy', policy,
                                      '--policy-config', str(policy_path), '--measurement-protocol',
                                      str(root / 'repo/configs/policy_measurement_single_pass.json'),
                                      '--repeat-id', '0', '--config-id', name, '--seed', '0', '--output', str(output)],
                         'score_argv': ['scripts/evaluate.py', '--result', str(output / 'chunk_result.json'),
                                        '--ground-truth', scene['ground_truth'], '--manifest', scene['sequence_manifest'],
                                        '--out', str(output / 'score.json'), '--require-costs'],
                         'input_manifest': scene['runner_manifest'], 'sequence_manifest': scene['sequence_manifest'],
                         'ground_truth': scene['ground_truth'], 'input_hashes': {
                             'input_manifest': scene['hashes']['runner_manifest'],
                             'sequence_manifest': scene['hashes']['sequence_manifest'],
                             'ground_truth': scene['hashes']['ground_truth']}})
        workers.append({'sequence_id': scene['sequence_id'], 'jobs': jobs,
                        'same_physical_gpu_required_within_worker': True, 'warmup_runs': 0})
    return {'kind': 'single_pass_jobs_v1', 'split': 'test', 'workers': workers}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    for key in ('backups', 'frozen', 'study', 'out'):
        prepare.add_argument('--' + key, type=Path, required=True)
    prepare.add_argument('--remote-root', default='/home/ubuntu/validation-task')
    freeze = sub.add_parser('freeze')
    freeze.add_argument('--resume', type=Path, required=True)
    freeze.add_argument('--new-inventory', type=Path, required=True)
    freeze.add_argument('--out', type=Path, required=True)
    audit = sub.add_parser('audit')
    for key in ('backups', 'frozen', 'out'):
        audit.add_argument('--' + key, type=Path, required=True)
    audit.add_argument('--split', choices=('val', 'test'), default='val')
    audit.add_argument('--freeze', type=Path, help='Required for held-out test artifact audit')
    tests = sub.add_parser('test-jobs')
    for key in ('resume', 'freeze', 'test-progress', 'frozen', 'out'):
        tests.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    if args.command == 'prepare':
        args.out.mkdir(parents=True, exist_ok=False)
        frozen = json.loads((args.frozen / 'plan.json').read_text())
        if digest(args.study) != frozen['study_manifest']['sha256']:
            raise ValueError('Global split declaration differs from frozen study hash')
        inventory = audit_backups(args.backups, frozen)
        resume = plan_resume(inventory, frozen, json.loads(args.study.read_text()), args.remote_root)
        old_jobs = json.loads((args.frozen / 'jobs.json').read_text())['jobs']
        atomic_json(args.out / 'audited-inventory.json', inventory)
        atomic_json(args.out / 'resume-plan.json', resume)
        atomic_json(args.out / 'new-validation-jobs.json', {'kind': 'single_pass_jobs_v1', 'split': 'val',
                                                        'workers': missing_jobs(resume, old_jobs)})
        print(json.dumps({k: resume[k] for k in ('new_validation_runs', 'final_test_runs_if_primary_eligible',
                                                'automatic_repeats', 'full_video_warmups_for_new_runs')}))
    elif args.command == 'freeze':
        if args.out.exists():
            raise FileExistsError('Frozen selections are immutable')
        resume = json.loads(args.resume.read_text())
        new = json.loads(args.new_inventory.read_text())
        if new.get('test_scores_read') is not False:
            raise ValueError('Test results cannot enter validation freeze')
        saved = [p['candidate'] for p in resume['selected_saved_pairs']]
        saved += [p['reference'] for p in resume['selected_saved_pairs']]
        pairs, missing = choose_saved(saved + new['records'], resume['config_ids'], resume['sequence_ids'])
        failed = {(r['config_id'], r['sequence_id']) for r in new['failed_attempts']}
        if any((r['config_id'], r['sequence_id']) not in failed for r in missing):
            raise ValueError('Missing completed validation pairs; freeze/test refused')
        result = select_single_pass(pairs, resume['config_ids'], resume['sequence_ids'], failed_attempts=new['failed_attempts'])
        result['retained_failed_attempts'] = resume['retained_failed_attempts'] + new['failed_attempts']
        result['all_budgets_frozen_before_any_test'] = True
        atomic_json(args.out, result)
    elif args.command == 'audit':
        if args.out.exists():
            raise FileExistsError('Audited inventory is immutable')
        frozen = json.loads((args.frozen / 'plan.json').read_text())
        allowed = None
        if args.split == 'test':
            if not args.freeze:
                raise ValueError('Held-out test audit requires a frozen validation setting')
            selection = json.loads(args.freeze.read_text())
            if (selection.get('kind') != 'single_pass_validation_freeze_v1'
                    or selection.get('all_budgets_frozen_before_any_test') is not True
                    or selection.get('test_data_used') is not False):
                raise ValueError('Validation-only frozen settings required before reading test scores')
            primary = selection['selections'][0]['chosen_config_id']
            if not primary:
                raise ValueError('No primary setting selected; test scores remain unopened')
            allowed = {'fixed_48', primary}
        inventory = audit_backups(args.backups, frozen, split=args.split, allowed_config_ids=allowed)
        atomic_json(args.out, inventory)
    else:
        if args.out.exists():
            raise FileExistsError('Test job declaration is immutable')
        jobs = test_jobs(json.loads(args.resume.read_text()), json.loads(args.freeze.read_text()),
                         json.loads(args.test_progress.read_text()), json.loads((args.frozen / 'plan.json').read_text()))
        atomic_json(args.out, jobs)


if __name__ == '__main__':
    main()
