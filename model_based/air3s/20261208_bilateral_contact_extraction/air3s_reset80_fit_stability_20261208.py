"""Compare airframe and battery landmarks before and after the open correction."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,rays_for_pixels

LABELS=['airframe_left','airframe_right','battery_label_left','battery_label_right']
POINTS=np.asarray([(584,553),(773,550),(695,609),(724,626)],dtype=np.float32)


def read(path):
    return json.loads(path.read_text())


def native_coordinates(folder,pixels,hand):
    sample=json.loads((folder/'camera.jsonl').read_text().splitlines()[1])
    meta=read(folder/'manifest.json')['devices']['camera']
    k=camera_model(meta['rgb'])
    tcp=from_wxyz(sample['tcp_pose_m_wxyz'])
    cam=tcp@hand
    depth=cv2.imread(str(folder/sample['depth_file']),-1)*sample['depth_mm_per_unit']
    out=[]
    for pixel in pixels:
        x,y=np.rint(pixel).astype(int)
        points=NativeDepthRegion(meta,k,(int(x)-5,int(y)-5,11,11)).points(depth)[0]
        depth_stats=points[:,2]
        if len(points)<12 or np.ptp(np.percentile(depth_stats,[15,85]))>16.:
            raise RuntimeError('Landmark depth samples do not identify one surface')
        direction=rays_for_pixels([pixel],k)[0]
        optical=direction*np.median(depth_stats)*.001
        out.append(optical@cam[:3,:3].T+cam[:3,3])
    return np.array(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    images=[cv2.imread(str(folder/'rgb/002.png'),cv2.IMREAD_GRAYSCALE) for folder in (a.before,a.after)]
    points=POINTS.reshape(-1,1,2)
    mapped,flags,_=cv2.calcOpticalFlowPyrLK(*images,points,None,winSize=(27,27),maxLevel=2)
    reverse,reverse_flags,_=cv2.calcOpticalFlowPyrLK(*images[::-1],mapped,None,winSize=(27,27),maxLevel=2)
    if not flags.all() or not reverse_flags.all() or np.max(np.linalg.norm(reverse[:,0]-POINTS,axis=1))>.8:
        raise RuntimeError('Battery or airframe landmarks could not be matched reliably')
    c=a.root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
    hand=np.asarray(read(c)['T_camera_to_gripper'])
    first=native_coordinates(a.before,POINTS,hand)
    last=native_coordinates(a.after,mapped[:,0],hand)
    delta=(last-first)*1000.
    relative=np.mean(delta[2:],axis=0)-np.mean(delta[:2],axis=0)
    result=dict(landmarks={key:value.tolist() for key,value in zip(LABELS,delta)},
                battery_minus_airframe_xyz_mm=relative.tolist(),
                camera_registration_roundtrip_max_px=float(np.max(np.linalg.norm(reverse[:,0]-POINTS,axis=1))),
                scope='Paired roof features give a consistency check at the measured scale. The broad-pad contact surfaces are not verified.')
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
