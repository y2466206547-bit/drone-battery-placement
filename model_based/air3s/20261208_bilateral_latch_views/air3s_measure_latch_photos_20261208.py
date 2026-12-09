"""Review manually identified pressure faces in the recorded paired RGB-D."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from air3s_new_station_align_20261208 import HAND_EYE
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,rays_for_pixels


def read(path):
    return json.loads(path.read_text())


def measure(folder,uv):
    camera=read(folder/'manifest.json')['devices']['camera']
    model=camera_model(camera['rgb'])
    u,v=uv
    region=NativeDepthRegion(camera,model,(u-6,v-6,13,13))
    ray=rays_for_pixels([uv],model)[0]
    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    records=[]
    for line in (folder/'camera.jsonl').read_text().splitlines():
        rec=json.loads(line)
        depth=cv2.imread(str(folder/rec['depth_file']),-1)*rec['depth_mm_per_unit']
        points=region.points(depth)[0]
        if len(points)<25:
            raise RuntimeError('Insufficient depth on the visible pressure center')
        T=from_wxyz(rec['tcp_pose_m_wxyz'])@hand
        q=np.percentile(points[:,2],(20,50,80))
        xyz=T[:3,:3]@ray*q[1]+1000.*T[:3,3]
        records.append(dict(frame=rec['rgb_file'],point_count=len(points),depth_quantiles_mm=q.tolist(),world_mm=xyz.tolist()))
    coordinates=np.array([r['world_mm'] for r in records])
    return dict(path=str(folder),latch_pixel_uv=list(uv),median_world_mm=np.median(coordinates,axis=0).tolist(),
                range_world_mm=np.ptp(coordinates,axis=0).tolist(),samples=records)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--left',nargs=2,type=int)
    parser.add_argument('--right',nargs=2,type=int)
    parser.add_argument('--right-note')
    args=parser.parse_args()
    data={}
    for name,uv in (('left',args.left),('right',args.right)):
        if uv is None:
            continue
        parent=args.run/name
        folder=next(parent/profile for profile in ('hd','halt_hd','standard')
                    if (parent/profile/'rgb/002.png').is_file())
        data[name]=measure(folder,uv)
    data['right_photograph_note']=args.right_note
    data['scope']='Manual image and native depth review at stationary wrist poses. No gripper contact verification.'
    (args.run/'photo_review.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:{x:y for x,y in v.items() if x!='samples'} if isinstance(v,dict) else v
                       for k,v in data.items()},indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
