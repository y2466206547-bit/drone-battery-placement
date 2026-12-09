"""Measure the same supported battery tail immediately before and after opening."""
import json
from pathlib import Path

import cv2
import numpy as np

from air3s_new_station_align_20261208 import ARCHIVE,HAND_EYE,read,records
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

OUT=Path('/tmp/air3s-reset80-supported-release-20261208/20261208T071045.149817Z')
PREVIOUS=ARCHIVE/'20261208T052552.030457Z/regrasp_support_recheck.json'


def measure(folder,marker,tail_roi,top_roi):
    meta=read(folder/'manifest.json')['devices']['camera']
    k=camera_model(meta['rgb'])
    regions=[NativeDepthRegion(meta,k,rect) for rect in (tail_roi,top_roi)]
    rays=rays_for_pixels(marker,k)
    hand=np.array(read(HAND_EYE)['T_camera_to_gripper'])
    values=[]
    for row in records(folder):
        z=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        data=[region.points(z)[0] for region in regions]
        fit=plane_summary(data[0])
        if not fit or fit['fraction_within_3mm']<.70 or fit['optical_axis_z_mm'] is None:
            raise RuntimeError(f'Insufficient consistent tail depth at {folder}: {fit}')
        n=np.array(fit['normal_color'])
        marks=rays*(fit['optical_axis_z_mm']*n[2]/(rays@n))[:,None]*.001
        W=from_wxyz(row['tcp_pose_m_wxyz'])@hand
        world=(marks@W[:3,:3].T+W[:3,3])*1000.
        deck=plane_summary(data[1])
        pitch=None
        if deck and deck['fraction_within_3mm']>=.67:
            up=W[:3,:3]@np.asarray(deck['normal_color'])
            up*=np.sign(up[2])
            guide=np.array([.9999846,.0055511,0.])
            pitch=float(np.rad2deg(np.arctan2(-up@guide,up[2])))
        values.append(dict(button_world_mm=world[0].tolist(),led_midpoint_world_mm=world[1:].mean(axis=0).tolist(),
                           tail_fit=fit,top_fit=deck,pitch_candidate_deg=pitch,
                           tcp_pose_m_wxyz=row['tcp_pose_m_wxyz']))
    return values


def static_rgb_check():
    im=cv2.imread(str(OUT/'before_release/rgb/002.png'),0)
    after=cv2.imread(str(OUT/'rgb/002.png'),0)
    points=np.array([(281.,323.),(288.,323.),(370.,321.),(377.,318.),(220.,325.),(443.,322.)],
                    np.float32).reshape(-1,1,2)
    tracked,valid,_=cv2.calcOpticalFlowPyrLK(im,after,points,None,winSize=(19,19),maxLevel=2)
    back,valid_b,_=cv2.calcOpticalFlowPyrLK(after,im,tracked,None,winSize=(19,19),maxLevel=2)
    taken=valid.ravel().astype(bool)&valid_b.ravel().astype(bool)
    taken&=np.linalg.norm(points[:,0]-back[:,0],axis=1)<.8
    movement=tracked[taken,0]-points[taken,0]
    return dict(airframe_marker_count=int(len(movement)),median_image_shift_px=np.median(movement,axis=0).tolist(),
                max_airframe_feature_shift_px=float(np.max(np.linalg.norm(movement,axis=1))))


def main():
    a=measure(OUT/'before_release',[(318.3,434.0),(336.4,433.8),(350.5,433.2),(358.8,432.2)],
              (309,418,51,29),(309,341,55,29))
    b=measure(OUT,[(313.0,446.0),(335.7,445.6),(351.4,445.2),(361.6,445.)],
              (302,429,67,28),(309,346,55,31))
    record=read(OUT/'device_readback.json')
    old=read(PREVIOUS)
    a_button=np.array([p['button_world_mm'] for p in a])
    b_button=np.array([p['button_world_mm'] for p in b])
    a_led=np.array([p['led_midpoint_world_mm'] for p in a])
    b_led=np.array([p['led_midpoint_world_mm'] for p in b])
    button_change=np.median(b_button,axis=0)-np.median(a_button,axis=0)
    led_change=np.median(b_led,axis=0)-np.median(a_led,axis=0)
    tcp=np.array([r['tcp_pose_m_wxyz'][:3] for r in (*a,*b)])
    difference=float(np.abs(button_change[2])-abs(old['tail_button_height_change_mm']))
    report=dict(method='Matched registered tail-face button and LED row in three stationary snapshots before and after opening.',
                before_button_world_mm=np.median(a_button,axis=0).tolist(),
                after_button_world_mm=np.median(b_button,axis=0).tolist(),
                button_shift_world_mm=button_change.tolist(),led_shift_world_mm=led_change.tolist(),
                previous_tail_drop_mm=-old['tail_button_height_change_mm'],
                change_in_magnitude_from_previous_mm=difference,
                max_tcp_translation_between_frames_mm=float(max(np.linalg.norm(tcp[:,None]-tcp[None,:],axis=-1).ravel())*1000),
                airframe_image_check=static_rgb_check(),before=a,after=b,
                arm_motion_commands=record['arm_motion_commands'],open_position_raw=record['open_samples'][-1]['position_raw'],
                scope='Rear tail height and change under the observed support. Pitch candidates are diagnostics.')
    (OUT/'support_observation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('before','after')},indent=2))
    print('Pitch estimates',[r['pitch_candidate_deg'] for r in a],[r['pitch_candidate_deg'] for r in b])

if __name__=='__main__':
    main()
