"""No network/GPU: restore paths, immutable inputs and actual RGB-byte checks."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from adaptive_point4d.inputs import load_inputs

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('requested_host',ROOT/'scripts/prepare_requested_validation_host.py')
host=importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


def add(tar,name,data=b'fixture'):
    entry=tarfile.TarInfo(name);entry.size=len(data);tar.addfile(entry,io.BytesIO(data))


class ValidationHostTest(unittest.TestCase):
    def test_selected_inputs_only_and_existing_files_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'inputs.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                for name in host.SEQUENCES:
                    add(tar,'val/'+name+'/anno.npz')
                    add(tar,'val/'+name+'/rgbs/rgb_00000.jpg')
                    add(tar,'val/'+name+'/masks/not-needed.png')
                add(tar,'val/another_sequence/rgbs/not-needed.jpg')
            result=host.extract_validation_inputs(archive,root/'dataset')
            self.assertEqual(result[host.SEQUENCES[0]],{'annotations':1,'images':1})
            files=list((root/'dataset').rglob('*'))
            self.assertEqual(sum(p.is_file() for p in files),4)
            with self.assertRaises(FileExistsError):host.extract_validation_inputs(archive,root/'dataset')
            self.assertEqual((root/'dataset/val'/host.SEQUENCES[0]/'anno.npz').read_bytes(),b'fixture')

    def test_archive_traversal_and_selected_links_are_refused(self):
        for bad in ('../escape','/escape','val/ani1_new_f/../escape','val\\ani1_new_f\\escape'):
            with self.subTest(path=bad),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);archive=root/'bad.tar.gz'
                with tarfile.open(archive,'w:gz') as tar:add(tar,bad)
                with self.assertRaises(ValueError):host.extract_validation_inputs(archive,root/'dataset')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'link.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                item=tarfile.TarInfo('val/ani1_new_f/rgbs/link.jpg')
                item.type=tarfile.SYMTYPE;item.linkname='/outside';tar.addfile(item)
            with self.assertRaisesRegex(ValueError,'links refused'):
                host.extract_validation_inputs(archive,root/'dataset')

    def test_exact_file_hash_and_laptop_download_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint';path.write_bytes(b'abcd')
            digest=hashlib.sha256(b'abcd').hexdigest()
            self.assertEqual(host.verify_file(path,4,digest)['bytes'],4)
            path.write_bytes(b'abce')
            with self.assertRaisesRegex(ValueError,'SHA256'):host.verify_file(path,4,digest)
            with mock.patch.object(host.platform,'system',return_value='Darwin'):
                with self.assertRaisesRegex(RuntimeError,'Linux-host-only'):
                    host.main(['--download','--receipt',str(Path(directory)/'receipt.json')])
            self.assertFalse((Path(directory)/'receipt.json').exists())

    def test_changed_rgb_is_rejected_despite_identical_dimensions_and_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);decl_dir=root/'configs/requested/inputs'
            videos=[]
            for name in host.SEQUENCES:
                folder=decl_dir/name;folder.mkdir(parents=True)
                original=ROOT/'configs/requested-validation-single-pass/inputs'/name
                manifest=json.loads((original/'sequence_manifest.json').read_text())
                manifest['frame_ids']=[0,1,2]
                (folder/'sequence_manifest.json').write_text(json.dumps(manifest))
                (folder/'ground_truth.json').write_text('{}')
                rgb=root/'dataset/val'/name/'rgbs';rgb.mkdir(parents=True)
                for index in range(3):
                    cv2.imwrite(str(rgb/f'rgb_{index:05d}.png'),np.full((8,12,3),index*30,dtype=np.uint8))
                annotation=rgb.parent/'anno.npz';annotation.write_bytes(b'synthetic-annotation')
                runner=json.loads((original/'runner_manifest.json').read_text())
                runner.update(input=str(rgb),max_frames=3)
                runner['input_bridge'].update(annotation_sha256=host.sha256(annotation),
                    sequence_manifest_sha256=host.sha256(folder/'sequence_manifest.json'),
                    ground_truth_sha256=host.sha256(folder/'ground_truth.json'))
                p=folder/'runner_manifest.json';p.write_text(json.dumps(runner))
                *_,info=load_inputs(p)
                runner['input_bridge'].update({key:info[key] for key in
                    ('processed_images_sha256','query_uv_sha256','query_ids_sha256')})
                p.write_text(json.dumps(runner))
                videos.append({'sequence_id':name,'frame_count':3,'query_count':32,
                    'artifacts':{f:{'sha256':host.sha256(folder/f)} for f in
                        ('sequence_manifest.json','ground_truth.json','runner_manifest.json')}})
            declaration=decl_dir.parent/'declaration.json'
            declaration.write_text(json.dumps({'videos':videos}))
            result=host.validate_frozen_inputs(declaration,root)
            self.assertEqual(len(result),2)
            changed=root/'dataset/val'/host.SEQUENCES[0]/'rgbs/rgb_00000.png'
            cv2.imwrite(str(changed),np.full((8,12,3),123,dtype=np.uint8))
            with self.assertRaisesRegex(ValueError,'Frozen RGB/query bytes differ'):
                host.validate_frozen_inputs(declaration,root)
