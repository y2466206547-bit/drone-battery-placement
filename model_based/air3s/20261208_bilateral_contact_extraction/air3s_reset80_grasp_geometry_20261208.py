"""Register the old side geometry to the supported battery in this round."""
import json
from pathlib import Path

import cv2
import numpy as np

from air3s_new_station_align_20261208 import ARCHIVE,read,records
from air3s_regrasp_observation_20261208 import HAND
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import camera_model,rays_for_pixels

REAR=ARCHIVE/'20261208T071045.149817Z'
LEFT=ARCHIVE/'20261208T071623.130418Z'
OLD=ARCHIVE/'20261208T055051.452333Z'
RIGHT=ARCHIVE/'20261208T055929.527213Z/right'


def intersect(uv,k,T,normal,center):
    n=T[:3,:3].T@normal
    moment=(center-T[:3,3]*1000)@normal
    rays=rays_for_pixels(uv,k)
    camera=rays*(moment/(rays@n))[:,None]
    return camera@T[:3,:3].T+T[:3,3]*1000.


def measure():
    inspected=read(LEFT/'left_measurement.json')
    current=read(REAR/'support_observation.json')
    roof=inspected['left_flank_measurements']
    meta=read(REAR/'manifest.json')['devices']['camera']
    k=camera_model(meta['rgb'])
    edges=[(310,345),(307,383),(350,345),(361,383)]
    aft_contour=[(279,421),(388,421),(279,426),(389,426)]
    axes=[]
    tails=[]
    widths=[]
    for row,top,tail in zip(records(REAR),roof,current['after']):
        cam=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        pn=np.array(top['top']['normal_world'])
        pn*=np.sign(pn[2])
        W=intersect(edges,k,cam,pn,np.array(top['top']['center_world_mm']))
        vector=(W[0]+W[2]-W[1]-W[3])*.5
        vector/=np.linalg.norm(vector)
        n=np.array(tail['tail_fit']['normal_color'])
        n=cam[:3,:3]@n
        Wtail=intersect(aft_contour,k,cam,n,np.array(tail['button_world_mm']))
        widths.extend([np.linalg.norm(Wtail[i+1]-Wtail[i]) for i in (0,2)])
        tails.append(Wtail.mean(axis=0))
        axes.append((vector,pn))
    f=np.median([x[0] for x in axes],axis=0)
    f/=np.linalg.norm(f)
    n=np.median([x[1] for x in axes],axis=0)
    S=np.cross(n,f)
    S/=np.linalg.norm(S)
    N=np.cross(f,S)
    O=np.median(tails,axis=0)
    current_frame=np.eye(4)
    current_frame[:3,:3]=np.column_stack([S,N,f])
    current_frame[:3,3]=np.array(current['after_button_world_mm'])*.001

    previous=read(OLD/'regrasp_observations.json')
    old_f=np.median([x['axis_from_top_edges'] for x in previous['new_rear']],axis=0)
    old_f/=np.linalg.norm(old_f)
    old_n=-np.median([x['top']['normal_world'] for x in previous['left']],axis=0)
    old_s=np.cross(old_n,old_f)
    old_s/=np.linalg.norm(old_s)
    old_R=np.column_stack([old_s,np.cross(old_f,old_s),old_f])
    old_p=np.median([x['button'] for x in previous['new_rear']],axis=0)
    old_frame=np.eye(4)
    old_frame[:3,:3]=old_R
    old_frame[:3,3]=old_p
    transfer=current_frame@np.linalg.inv(old_frame)
    rel=transfer[:3,:3]
    from scipy.spatial.transform import Rotation
    button_z=current['after_button_world_mm'][2]
    # The reference lower contact range is a candidate inferred from the
    # observed tail and flat-shell depth. It does not represent contact proof.
    pad_z_for_preview=button_z-6.0
    return dict(rear_center_mm=O.tolist(),rear_visible_width_samples_mm=widths,
                preliminary_pad_center_mm=[float(O[0]+16.),float(O[1]),float(pad_z_for_preview)],
                guide_forward_unit=f.tolist(),
                top_normal=N.tolist(),body_yaw_deg=float(np.rad2deg(np.arctan2(f[1],f[0]))),
                body_pitch_deg=float(np.rad2deg(np.arctan2(f[2],np.linalg.norm(f[:2])))),
                old_to_new_supported_shell=transfer.tolist(),old_to_new_rotation_deg=float(
                    np.rad2deg(Rotation.from_matrix(rel).magnitude())),old_reference=str(RIGHT),
                current_frame=current_frame.tolist(),old_frame=old_frame.tolist(),
                scope='Rigid transfer of the previous right shell landmarks. Lower-right physical clearance needs a current view.')


if __name__=='__main__':
    m=measure()
    o=Path('/tmp/air3s-reset80-grasp-geometry-20261208.json')
    o.write_text(json.dumps(m,indent=2)+'\n')
    print(json.dumps(m,indent=2))
