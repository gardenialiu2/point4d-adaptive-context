"""Synthetic audit checks; generated arrays are not tracking results."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from run_five_scene_sweep import CHECKPOINT_SHA256, LENGTHS, checksums, write_json
from summarize_five_scene_sweep import summarize


def fixture(root, failed=False):
    for gpu,clips in enumerate([['s0','s4'],['s1'],['s2'],['s3']]):
        shard=root/f'gpu{gpu}';shard.mkdir(parents=True)
        results=[]
        for clip in clips:
            for length in LENGTHS:
                folder=shard/f'{clip}-fixed{length}';folder.mkdir()
                status='oom' if failed and clip=='s0' and length==128 else 'completed'
                row={'clip':clip,'length':length,'status':status,'directory':folder.name}
                results.append(row)
                record={**row,'cohort_sha256':'cohort','seed':0,'source_file_sha256':{'source':'hash'},
                    'hardware':{'frozen':True,'gpu_uuid':f'GPU-{gpu}','checkpoint_sha256':CHECKPOINT_SHA256,
                                'upstream_commit':'pinned','torch_version':'2.6.0+cu124','cuda_version':'12.4'},
                    'summary':{'mean_epe':1.,'median_tracking_seconds':2.,'max_peak_allocated_bytes':3,'max_peak_reserved_bytes':4},
                    'repetitions':[]}
                if status=='completed':
                    for repeat in range(3):
                        record['repetitions'].append({'repeat':repeat,'all_finite':True,
                            'score':{'epe':1.,'n_missing_pred':0,'n_valid':320,'scale_defined':True},
                            'costs':{'tracking_seconds':2.}})
                        np.savez(folder/f'tracks-{repeat}.npz',traj=np.zeros((10,32,3)),conf=np.ones((10,32)),frame_ids=np.arange(10))
                write_json(folder/'run.json',record);checksums(folder)
        write_json(shard/'sweep.json',{'status':'completed','cohort_sha256':'cohort','frames_per_scene':10,'results':results})
        checksums(shard)


def test_failure_is_not_dropped_from_aggregate(tmp_path):
    fixture(tmp_path,failed=True)
    report=summarize(tmp_path)
    assert report['completed_jobs']==29 and report['measured_repetitions']==87
    row=next(x for x in report['aggregates'] if x['length']==128)
    assert row['completed_scenes']==4 and not row['complete_five_scene_cohort']
    assert 'mean_scene_epe' not in row


def test_gpu_migration_rejected_even_with_updated_checksums(tmp_path):
    fixture(tmp_path)
    folder=tmp_path/'gpu0/s0-fixed128'
    d=json.loads((folder/'run.json').read_text());d['hardware']['gpu_uuid']='GPU-other'
    write_json(folder/'run.json',d);checksums(folder)
    with pytest.raises(AssertionError,match='moved between GPUs'): summarize(tmp_path)


def test_corrupted_prediction_rejected_by_hash(tmp_path):
    fixture(tmp_path)
    path=tmp_path/'gpu0/s0-fixed32/tracks-0.npz'
    with path.open('ab') as f:f.write(b'altered')
    with pytest.raises(ValueError,match='Checksum'): summarize(tmp_path)
