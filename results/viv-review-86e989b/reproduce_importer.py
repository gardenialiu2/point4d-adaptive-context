import json,tempfile
from pathlib import Path
import numpy as np
from adaptive_point4d.pointodyssey import build_manifest_from_annotation,write_manifest_dir
from adaptive_point4d.contracts import validate_manifest
checks={}
with tempfile.TemporaryDirectory() as directory:
 root=Path(directory);path=root/'anno.npz'
 world=np.array([[[10.,0.,2.]],[[10.1,0.,2.]],[[10.2,0.,2.]]])
 flags=np.ones((3,1),dtype=bool);uv=np.array([[[300.,200.]],[[325.,200.]],[[350.,200.]]])
 e=np.broadcast_to(np.eye(4),(3,4,4)).copy();e[:,0,3]=-10
 k=np.broadcast_to(np.array([[500.,0.,300.],[0.,500.,200.],[0.,0.,1.]]),(3,3,3)).copy()
 np.savez(path,trajs_3d=world,trajs_2d=uv,visibs=flags,valids=flags,extrinsics=e,intrinsics=k)
 m,g,n=build_manifest_from_annotation(path,'tiny','family','train');validate_manifest(m)
 checks['camera_and_pixels']={'coordinate_label':g.coordinate_frame,'returned_first_3d':g.trajectories[0,0].tolist(),'expected_first_3d':(world[0,0]+e[0,:3,3]).tolist(),'returned_first_pixel':m.queries[0].pixel_xy,'expected_resized_pixel':(uv[0,0]*[518/960,294/540]).tolist(),'manifest_validation':'passes','action_menu':m.lengths,'manifest_version':m.manifest_version}
 first=write_manifest_dir(path,root/'output','one','family','train');second=write_manifest_dir(path,first,'two','family','train');checks['overwrite']={'first_sequence':'one','result_after_second_call':json.loads((second/'sequence_manifest.json').read_text())['sequence_id']}
 uv[0,0]=[np.nan,np.nan];visible=flags.copy();visible[0,0]=False;valid=flags.copy();valid[0,0]=False
 np.savez(root/'late.npz',trajs_3d=world,trajs_2d=uv,visibs=visible,valids=valid)
 m,g,n=build_manifest_from_annotation(root/'late.npz','late','family','train');validate_manifest(m)
 checks['future_initialization']={'manifest_start_frame':m.frame_ids[0],'initial_visible':bool(g.visibility[0,0]),'initial_valid':bool(g.valid[0,0]),'returned_pixel':m.queries[0].pixel_xy,'pixel_source_frame':1,'manifest_validation':'passes'}
print(json.dumps(checks,indent=2))
