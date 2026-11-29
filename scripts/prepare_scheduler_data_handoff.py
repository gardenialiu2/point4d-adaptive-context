"""Audit saved Point4D collection artifacts and prepare a portable CPU handoff."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import numpy as np

LENGTHS = [32, 48, 64, 80, 96, 128]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--collection-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    root, out = args.collection_root, args.output
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((root/'split-results/train/previous_accepted.json').read_text())
    complete = json.loads((root/'split-results/train/previous_accepted-complete-100.json').read_text())
    validation = json.loads((root/'split-results/val/previous_accepted.json').read_text())
    key = lambda r: (r['sequence_id'], r['boundary_index'], r['state_id'])
    old_by_key = {key(r):r for r in original}
    complete_by_key = {key(r):r for r in complete}
    assert len(old_by_key)==98 and len(complete_by_key)==100 and len(validation)==20
    assert all(complete_by_key[k]==r for k,r in old_by_key.items()), 'Original rows changed in completed export'
    replacements = [r for r in complete if key(r) not in old_by_key]
    assert sorted((r['sequence_id'],r['boundary_index']) for r in replacements)==[('ani18_new_f',15),('ani18_new_f',17)]
    labels = complete + validation
    by_run = {r['source_hashes']['run.json']:r for r in labels}
    original_ids = {r['source_hashes']['run.json'] for r in original}
    train_families = {r['scene_family_id'] for r in complete}
    val_families = {r['scene_family_id'] for r in validation}
    assert not train_families & val_families
    archives = {}
    for split in ['train','val']:
        m=json.loads((root/f'split-results/{split}/manifest.json').read_text())
        for a in m['boundary_archives']:
            archives[a['path']]={'sha256':a['sha256'],'split':split,'declared_in_original_manifest':True}
    for worker,name in [('40azznn2','3451b207c3da6d22f4d1a54b'),('40azznn2','fd023350810af9934ff0a8cd'),
                        ('40azznn2','aacdd7e06b13e8cf20e644aa'),('js2kifsi','423d49b273ff3c0b3637e687')]:
        archives[f'{worker}/{name}.tar.gz']={'sha256':None,'split':'train','declared_in_original_manifest':False}
    index, seen = [], set()
    files_verified, npz_checked, source_bytes = 0, 0, 0
    max_label_diff = 0.
    for number,(relative,expected) in enumerate(archives.items(),1):
        path=root/'backups'/relative
        archive_bytes=path.read_bytes()
        actual_sha=digest(archive_bytes)
        if expected['sha256']:assert expected['sha256']==actual_sha
        data={}
        with tarfile.open(fileobj=io.BytesIO(archive_bytes),mode='r|gz') as tf:
            for member in tf:
                if member.isfile():data[member.name]=tf.extractfile(member).read()
        run_bytes=data['boundary/run.json']
        run=json.loads(run_bytes)
        run_sha=digest(run_bytes)
        row=by_run.get(run_sha)
        ledger=json.loads(data['boundary/pass_ledger.json'])
        state=json.loads(data['boundary/incoming_state.json'])
        gt_bytes=data['inputs/ground_truth.json']
        gt=json.loads(gt_bytes)
        assert run['status']=='completed' and run['frame_count']==1000
        assert state['ground_truth_initialized'] is False
        sequence=gt['sequence_id']
        prefix_count=run['prefix_chunks']
        assert len(ledger['shared_prefix'])==prefix_count
        prefix_end=run['source_prefix_end']
        candidate_start=run['candidate_start_frame']
        assert candidate_start==prefix_end-7
        assert run['candidate_lengths']==LENGTHS
        assert gt['coordinate_frame']=='frame0_camera' and gt['frame_ids']==list(range(1000))
        query_ids=gt['query_ids']
        assert len(query_ids)==32
        truth=np.asarray(gt['trajectories'],dtype=float)
        valid=np.asarray(gt['valid'],dtype=bool) & np.isfinite(truth).all(axis=-1)
        delayed_start=candidate_start+128
        new_start=prefix_end+1
        delayed_count=int(valid[delayed_start:].sum())
        all_new_count=int(valid[new_start:].sum())
        if row:
            assert row['sequence_id']==sequence and row['query_ids']==query_ids
            assert row['state_id']==state['state_id']
            assert row['incoming_completed_through_frame']==prefix_end
            assert row['scoring_frame_ids']==list(range(delayed_start,1000))
            assert row['ground_truth_sha256']==digest(gt_bytes)
            for name,expected_hash in row['source_hashes'].items():
                assert digest(data['boundary/'+name])==expected_hash, (relative,name)
                files_verified+=1
            assert delayed_count>0
            cohort=('train_original98' if run_sha in original_ids else 'train_replacements2') if expected['split']=='train' else 'validation20'
        else:
            assert sequence=='ani18_new_f' and prefix_count in [18,20]
            assert delayed_count==0 and all_new_count>0
            cohort='originally_unscorable2'
        assert (sequence,prefix_count,state['state_id']) not in seen
        seen.add((sequence,prefix_count,state['state_id']))
        prefix_sources=[]
        for pass_index,entry in enumerate(ledger['shared_prefix']):
            name='boundary/'+entry['raw_output']
            with np.load(io.BytesIO(data[name]),allow_pickle=False) as z:
                assert z['traj_global'].shape==(48,32,3) and z['confidence'].shape==(48,32)
                assert np.isfinite(z['traj_global']).all() and np.isfinite(z['confidence']).all()
                frames=z['frame_ids'].tolist()
                assert frames==list(range(entry['start'],entry['end']+1))
                assert frames[-1]<=prefix_end
            prefix_sources.append({'pass':pass_index,'member':name,'sha256':digest(data[name]),'start':frames[0],'end':frames[-1]})
            npz_checked+=1
        branches={}
        for length in LENGTHS:
            name=f'boundary/branch_{length}/tracks.npz'
            assert ledger[f'branch_{length}'][0]['input_state_id']==state['state_id']
            with np.load(io.BytesIO(data[name]),allow_pickle=False) as z:
                pred=z['traj'].copy();frames=z['frame_ids'].tolist()
                assert frames==list(range(candidate_start,1000))
                assert z['query_ids'].tolist()==query_ids
                assert pred.shape==(len(frames),32,3) and np.isfinite(pred).all()
                assert np.isfinite(z['conf']).all()
            npz_checked+=1
            measured_error=None
            if delayed_count:
                selected=pred[delayed_start-candidate_start:]
                target=truth[delayed_start:]
                mask=valid[delayed_start:]
                norms=np.linalg.norm(selected,axis=-1)
                usable=mask & (norms>1e-8)
                assert usable.any()
                scale=float(np.median(np.linalg.norm(target,axis=-1)[usable]/norms[usable]))
                measured_error=float(np.linalg.norm(selected*scale-target,axis=-1)[mask].mean())
                diff=abs(measured_error-row[f'error_{length}'])
                max_label_diff=max(max_label_diff,diff)
                assert diff<=max(1e-6,1e-6*abs(row[f'error_{length}'])),(sequence,prefix_count,length,diff)
            branches[str(length)]={'member':name,'sha256':digest(data[name]),'shape':list(pred.shape),
                                    'start':frames[0],'end':frames[-1],'reproduced_delayed_epe':measured_error}
        if row:
            assert row['feature_source']['raw_output']==ledger['shared_prefix'][-1]['raw_output']
            assert row['feature_source']['output_state_id']==state['state_id']
        item={'cohort':cohort,'split':expected['split'],'sequence_id':sequence,'boundary_index':prefix_count,
              'state_id':state['state_id'],'archive_path':relative,'archive_sha256':actual_sha,
              'archive_bytes':len(archive_bytes),'archive_hash_in_original_manifest':expected['declared_in_original_manifest'],
              'run_sha256':run_sha,'ground_truth_sha256':digest(gt_bytes),
              'last_valid_ground_truth_frame':int(np.flatnonzero(valid.any(axis=1))[-1]),
              'query_count':32,'query_ids':query_ids,'prefix_end':prefix_end,'candidate_start':candidate_start,
              'delayed_start':delayed_start,'all_new_start':new_start,'end':999,
              'delayed_valid_point_frames':delayed_count,'all_new_valid_point_frames':all_new_count,
              'prefix_sources':prefix_sources,'branches':branches,
              'feature_status':'Raw completed-chunk tracks/confidence available; six-feature extraction still to be performed by Vivian'}
        index.append(item)
        source_bytes+=len(archive_bytes)
        if sequence=='animal8' and prefix_count==4:
            sample=out/'sample/animal8-b04'
            for name in ['boundary/run.json','boundary/pass_ledger.json','boundary/incoming_state.json',
                         'inputs/sequence_manifest.json','inputs/ground_truth.json',
                         *[p['member'] for p in prefix_sources],*[b['member'] for b in branches.values()]]:
                dest=sample/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data[name])
            write_json(sample/'label.json',row)
        print(f'Audited {number}/{len(archives)}: {cohort} {sequence} b{prefix_count:02}',flush=True)
    counts={c:sum(x['cohort']==c for x in index) for c in ['train_original98','train_replacements2','validation20','originally_unscorable2']}
    assert counts=={'train_original98':98,'train_replacements2':2,'validation20':20,'originally_unscorable2':2}
    summary={'status':'passed','counts':counts,'raw_archives_audited':len(index),'raw_archive_bytes':source_bytes,
             'branch_tracks_audited':len(index)*6,'npz_payloads_checked':npz_checked,
             'source_file_hashes_verified':files_verified,'max_reproduced_label_difference_m':max_label_diff,
             'train_scene_families':sorted(train_families),'validation_scene_families':sorted(val_families),
             'family_overlap':[],'completed_export_preserves_original98_exactly':True,
             'excluded_originals':[x for x in index if x['cohort']=='originally_unscorable2'],
             'cohort_rule':'Use original98 + validation20 for paired target ablation; alternatives remain explicitly separate',
             'not_established':'No assertion that a historical fitted model used 98 rather than completed100 without its training provenance'}
    write_json(out/'index.json',index)
    write_json(out/'audit.json',summary)
    write_json(out/'versions.json',{
        'train_original98':[x['run_sha256'] for x in index if x['cohort']=='train_original98'],
        'train_replaced100':[x['run_sha256'] for x in index if x['cohort'] in ['train_original98','train_replacements2']],
        'train_original100_all_new_eligible':[x['run_sha256'] for x in index if x['cohort'] in ['train_original98','originally_unscorable2']],
        'validation20':[x['run_sha256'] for x in index if x['cohort']=='validation20'],
    })
    fields=['cohort','sequence_id','boundary_index','state_id','run_sha256','ground_truth_sha256','archive_path','archive_sha256','archive_bytes',
            'prefix_end','delayed_start','all_new_start','last_valid_ground_truth_frame','delayed_valid_point_frames','all_new_valid_point_frames']
    with (out/'index.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(index)
    for src,dest in [('train/previous_accepted.json','train-original98.json'),
                     ('train/previous_accepted-complete-100.json','train-replaced100.json'),
                     ('val/previous_accepted.json','validation20.json')]:
        target=out/'exports'/dest;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((root/'split-results'/src).read_bytes())
    receipts=json.loads((root/'split-results/drive-upload-receipts.json').read_text())
    receipts=[r for r in receipts if r.get('split') in ['train','val']]
    receipts+=json.loads((root/'split-results/replacement-drive-receipts.json').read_text())
    downloads=[{'name':r['file_name'],'id':r['id'],'url':r['url'],'parent_id':r['parent_id']} for r in receipts]
    expected_parts={}
    for split in ['train','val']:
        for p in json.loads((root/f'split-results/{split}/manifest.json').read_text())['parts']:
            expected_parts[p['file']]=p
    for d in downloads:
        if d['name'] in expected_parts:d.update(expected_parts[d['name']])
        if d['name'] in ['3451b207c3da6d22f4d1a54b.tar.gz','fd023350810af9934ff0a8cd.tar.gz']:
            item=next(x for x in index if x['archive_path'].endswith(d['name']))
            d.update(sha256=item['archive_sha256'],bytes=item['archive_bytes'])
    write_json(out/'download_sources.json',downloads)
    print(json.dumps({k:v for k,v in summary.items() if k!='excluded_originals'},indent=2))


if __name__=='__main__':
    main()
