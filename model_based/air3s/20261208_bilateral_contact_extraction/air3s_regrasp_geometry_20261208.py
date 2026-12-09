"""Estimate the broad-pad grasp in a visible battery frame."""
from bisect import bisect_left
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from air3s_new_station_align_20261208 import ARCHIVE,HAND_EYE,read,records
from policy.deployment.hand_eye import from_wxyz,inverse
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

SUPPORT=Path('/tmp/air3s-supported-release-for-regrasp-20261208/20261208T052552.030457Z')
DEMOS=Path('data/battery_trials/old_extraction')
EPS=[
    ('20261206T081533.537895Z','rgb/000957.jpg',(313,447),(338,446),(371,444),(303,432,79,32),(305,354,53,29)),
    ('20261206T090241.546966Z','rgb/001062.jpg',(302,429),(328,428),(362,425),(291,413,85,31),(303,341,51,29)),
]
CURRENT=((315,446),(338,446),(372,445),(303,429,83,31),(306,354,58,28))


def nearest(stamps,t):
    right=min(len(stamps)-1,bisect_left(stamps,t))
    return right-1 if right and abs(stamps[right-1]-t)<abs(stamps[right]-t) else right


def observe_frame(folder,camera_row,tcp,feature,hand):
    button,first,last,tail_roi,top_roi=feature
    cam=read(folder/'manifest.json')['devices']['camera']
    model=camera_model(cam['rgb'])
    depth=cv2.imread(str(folder/camera_row['depth_file']),-1)*camera_row['depth_mm_per_unit']
    tail=NativeDepthRegion(cam,model,tail_roi).points(depth)[0]
    top=NativeDepthRegion(cam,model,top_roi).points(depth)[0]
    tail_fit=plane_summary(tail)
    top_fit=plane_summary(top)
    if (not tail_fit or not top_fit or tail_fit['fraction_within_3mm']<.65 or
            top_fit['fraction_within_3mm']<.65):
        raise RuntimeError(f'Could not measure the tail and top planes at {folder}: {tail_fit} {top_fit}')
    n0=np.array(tail_fit['normal_color'])
    n1=np.array(top_fit['normal_color'])
    rays=rays_for_pixels([button,first,last],model)
    points=rays*(tail_fit['optical_axis_z_mm']*n0[2]/(rays@n0))[:,None]*.001
    W=from_wxyz(tcp)@hand
    button_world,led1,led4=points@W[:3,:3].T+W[:3,3]
    side=led1-led4
    side/=np.linalg.norm(side)
    up=W[:3,:3]@n1
    if up[2]<0:
        up*=-1
    up-=side*(up@side)
    up/=np.linalg.norm(up)
    axis=np.cross(side,up)
    if axis[0]<0:
        axis*=-1
        side*=-1
    frame=np.eye(4)
    frame[:3,:3]=np.column_stack((side,up,axis))
    frame[:3,3]=button_world
    return frame,tail_fit,top_fit


def infer_demo(episode,rgb,feature,hand):
    d=DEMOS/episode
    rows=records(d)
    robot=[json.loads(l) for l in (d/'robot.jsonl').read_text().splitlines()]
    times=[r['t_ns'] for r in robot]
    stationary=next(row for row in rows if row['rgb_file']==rgb)
    pose=robot[nearest(times,stationary['t_ns'])]['tcp_pose_m_wxyz']
    frame,tail,top=observe_frame(d,stationary,pose,feature,hand)
    event=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
    stable=next(r for r in event if r.get('checkpoint')=='stable_regrasp')
    closed=robot[nearest(times,stable['t_ns'])]['tcp_pose_m_wxyz']
    offset=inverse(frame)@from_wxyz(closed)
    return dict(episode=episode,rgb_file=rgb,tab_support_pose_mm=(frame[:3,3]*1000.).tolist(),
                supported_object_attitude_deg=Rotation.from_matrix(frame[:3,:3]).as_euler('xyz',degrees=True).tolist(),
                local_grip_tcp_mm=(offset[:3,3]*1000.).tolist(),grip_wrt_object=offset.tolist(),
                grip_actual_raw=stable['position_raw'],tail_plane=tail,top_plane=top)


def derive():
    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    refs=[infer_demo(name,rgb,feature,hand) for name,rgb,*feature in EPS]
    live=[]
    for row in records(SUPPORT):
        orient,tail,top=observe_frame(SUPPORT,row,row['tcp_pose_m_wxyz'],CURRENT,hand)
        live.append(dict(pose=orient.tolist(),tail_plane=tail,top_plane=top))
    return refs,live


if __name__=='__main__':
    rr,lf=derive()
    for r in rr:
        print(r['episode'],r['tab_support_pose_mm'],r['local_grip_tcp_mm'],r['supported_object_attitude_deg'])
    for l in lf:
        frame=np.array(l['pose'])
        print('current',(frame[:3,3]*1000).round(2),
              Rotation.from_matrix(frame[:3,:3]).as_euler('xyz',degrees=True).round(2),
              [l[p]['fraction_within_3mm'] for p in ('tail_plane','top_plane')])
