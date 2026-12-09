"""Register the latest seated battery and guide against the preceding validated cycle."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from air3s_new_station_align_20261208 import ARCHIVE,HAND_EYE,UP,infer,read
from policy.deployment.hand_eye import from_wxyz

PREP=ARCHIVE/'20261209T053616.243051Z'
REFERENCE=ARCHIVE/'20261209T054157.120059Z'


def match(reference,current,pixels):
    before,after=[cv2.imread(str(folder/'rgb/002.png'),cv2.IMREAD_GRAYSCALE) for folder in (reference,current)]
    old=np.asarray(pixels,dtype=np.float32).reshape(-1,1,2)
    config=dict(winSize=(25,25),maxLevel=2)
    new,ok,_=cv2.calcOpticalFlowPyrLK(before,after,old,None,**config)
    returned,reverse,_=cv2.calcOpticalFlowPyrLK(after,before,new,None,**config)
    error=np.linalg.norm(returned[:,0]-old[:,0],axis=1)
    if not np.all(ok & reverse) or np.max(error)>.85:
        raise RuntimeError(f'Current pose features could not be registered: {error}')
    return old[:,0],new[:,0],error


def registration(capture):
    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    reference=read(REFERENCE/'plan.json')
    old_uv,new_uv,residual=match(PREP,capture,[(285,335),(384,334),(175,334),(473,327),(320,386),(342,386)])
    def read_pose(folder,uv):
        x,y=np.rint(uv[4]).astype(int)
        return infer(folder,[tuple(np.rint(p).astype(int)) for p in uv[:4]],hand,
                     power=uv[4:].tolist(),tail_roi=(int(x-17),int(y-11),67,28))
    old,new=read_pose(PREP,old_uv),read_pose(capture,new_uv)
    median=lambda rows,key:np.median([r[key] for r in rows],axis=0)
    old_rear,live_rear=median(old,'rear'),median(new,'rear')
    shift=live_rear-old_rear
    change=float(median(new,'yaw_deg')-median(old,'yaw_deg'))
    angle_spread=float(np.ptp([row['yaw_deg'] for row in new]))
    if np.linalg.norm(shift)>.006 or abs(change)>2. or angle_spread>1.25:
        raise RuntimeError(f'Airframe pose is outside the measured fixture envelope: {shift}, {change}, {angle_spread}')
    rotation=Rotation.from_euler('z',change,degrees=True)
    axis=rotation.apply(reference['guide']['guide_forward_world'])
    old_button,live_button=median(old,'tail_world'),median(new,'tail_world')
    delta=np.median(live_button-(rotation.apply(old_button-old_rear)+live_rear),axis=0)
    seat=float(delta@axis)
    if abs(seat)>.003 or abs(delta[2])>.004:
        raise RuntimeError(f'Battery seating differs from the verified fixture: {delta*1000.} mm')
    center=rotation.apply(np.asarray(reference['guide']['guide_datum_world_m'])-old_rear)+live_rear
    guide=dict(guide_forward_world=axis.tolist(),guide_datum_world_m=center.tolist(),
               source_frames=new, previous_airframe_reference_world_m=old_rear.tolist(),
               current_airframe_reference_world_m=live_rear.tolist(), transferred_heading_change_deg=change,
               relative_seating_shift_mm=seat*1000., feature_roundtrip_px=residual.tolist(),
               observed_tail_button_shift_mm=(delta*1000.).tolist(), matched_rear_pixels=new_uv.tolist(),
               body_shift_mm=(shift*1000.).tolist())
    previous_pose=from_wxyz(reference['start_tcp'])
    target=previous_pose.copy()
    across=np.cross(UP,axis)
    target[:3,:3]=np.column_stack((across,UP,axis))
    target[:3,3]=rotation.apply(previous_pose[:3,3]-old_rear)+live_rear
    target[:3,3]+=((center-target[:3,3])@across)*across
    return target,guide
