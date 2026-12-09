"""Estimate the two broad-pad targets from the current Air 3S RGB-D views."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import IN_PLACE_VIEWS
from air3s_new_station_align_20261208 import ARCHIVE,read,records
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_observation_20261208 import HAND,LEFT
from air3s_regrasp_right_oblique_20261208 import repeated_photo_cloud
from air3s_regrasp_space_20261208 import pose
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

REAR=ARCHIVE/'20261208T061103.972345Z'
RIGHT=ARCHIVE/'20261208T055929.527213Z/right'
REVIEW=ARCHIVE/'20261208T055051.452333Z/regrasp_observations.json'
OUT=Path('/tmp/air3s-regrasp-threeview-geometry-20261208')
PALM=np.array([
    [[-.064,-.052,-.169],[.064,.051,-.108]],
    [[-.061,-.047,-.109],[.061,.054,-.043]],
    [[-.060,.034,-.103],[.060,.122,.031]],
])
# Open gripping surface, knuckle, and narrow nose are bounded separately.
# The foreground RGB-D establishes the forward 26 mm and open finger spacing.
# Include outer and lower extensions from the head envelope for unobserved surfaces.
FINGER=np.array([
    [[.032,-.032,-.072],[.068,.047,-.009]],
    [[.030,-.028,-.017],[.063,.039,.015]],
    [[.028,-.023,.012],[.056,.035,.036]],
])
JAW_BOXES=np.r_[FINGER,FINGER*np.array([-1.,1.,1.])[None,None,:]]
JAW_BOXES[3:,:,0]=np.flip(JAW_BOXES[3:,:,0],axis=1)
BOXES=np.r_[PALM,JAW_BOXES]


def plane_points(folder,roi):
    meta=read(folder/'manifest.json')['devices']['camera']
    model=camera_model(meta['rgb'])
    region=NativeDepthRegion(meta,model,roi)
    for row in records(folder):
        depth=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        tf=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        yield region.points(depth)[0],model,tf


def rear_tail():
    result=[]
    for points,k,tf in plane_points(REAR/'rear_low',(300,401,77,28)):
        p=plane_summary(points)
        if not p or p['optical_axis_z_mm'] is None or p['fraction_within_3mm']<.67:
            raise RuntimeError('Tail plane does not have useful depth')
        n=np.array(p['normal_color'])
        uv=[(315,417),(290,416),(382,416),(284,407),(392,407)]
        rays=rays_for_pixels(uv,k)
        optical=rays*(p['optical_axis_z_mm']*n[2]/(rays@n))[:,None]*.001
        world=optical@tf[:3,:3].T+tf[:3,3]
        centers=np.mean(world[1:].reshape(2,2,3),axis=1)
        result.append(dict(center=np.mean(centers,axis=0).tolist(),button=world[0].tolist(),
                           widths=np.linalg.norm(world[1::2]-world[2::2],axis=1).tolist(),
                           tail_fit=p))
    return result


def static_cloud():
    def valid_old(folder):
        cloud=observe(folder,HAND)
        old=np.all((cloud>=[.118,-.681,.027])&(cloud<=[.250,-.601,.116]),axis=1)
        return cloud[~old]
    return np.vstack([observe(REAR/'rear_low',HAND),repeated_photo_cloud(LEFT),repeated_photo_cloud(RIGHT),
                     valid_old(IN_PLACE_VIEWS/'left/hd'),valid_old(IN_PLACE_VIEWS/'right/halt_hd')])


def geometry():
    review=read(REVIEW)
    tail_rows=rear_tail()
    tail=np.median([row['center'] for row in tail_rows],axis=0)
    button=np.median([row['button'] for row in tail_rows],axis=0)
    f=np.median([r['axis_from_top_edges'] for r in review['new_rear']],axis=0)
    yaw=float(np.rad2deg(np.arctan2(f[1],f[0])))
    pitch=float(np.rad2deg(np.arctan2(f[2],np.linalg.norm(f[:2]))))
    side=np.cross([0.,0.,1.],f)
    side/=np.linalg.norm(side)
    body_width=np.median([row['widths'] for row in tail_rows],axis=0)[0]
    cloud=static_cloud()
    band=(cloud[:,0]>.157)&(cloud[:,0]<.200)&(cloud[:,2]>.049)&(cloud[:,2]<.078)
    fbody=cloud[band]
    supported=[]
    for sign in (1.,-1.):
        d=(fbody-tail)@side*sign
        measured=fbody[(d>.013)&(d<.027)]
        surface=np.median((measured-tail)@side)*sign if len(measured) else np.nan
        supported.append(dict(support_points=int(len(measured)),median_lateral_extent_mm=float(surface*1000.),
                              median_world_z_mm=float(np.median(measured[:,2])*1000.) if len(measured) else None))
    midpoint_y=tail[1]+.5*(supported[0]['median_lateral_extent_mm']-supported[1]['median_lateral_extent_mm'])*.001
    if not np.isfinite(midpoint_y) or abs(midpoint_y-tail[1])>.003:
        raise RuntimeError('Oblique side extents disagree with the rear silhouette')
    report=dict(tail=tail.tolist(),button=button.tolist(),tail_observations=tail_rows,
                shell_midpoint_y_m=float(midpoint_y),outer_shell_width_m=float(body_width),
                nominal_axis=f.tolist(),yaw_deg=yaw,pitch_deg=pitch,
                side_evidence=supported,initial_model_broad_pad_tcp_x_m=float(tail[0]+.0333),
                pad_local_axis_center_m=-.015,
                note='Rear silhouette and side depth constrain shell pose. Hand-measured pad offset locates the projected broad-pad center.')
    return report,cloud


def trees_for_geometry(report,cloud):
    tail=np.array(report['tail'])
    # Upper and lower shell segments are near parallel here. This explicit shell
    # allowance is only used for closing, where those points are expected contact.
    is_battery=np.all((cloud>=[tail[0]-.005,tail[1]-.028,.034])&
                     (cloud<=[tail[0]+.069,tail[1]+.027,.091]),axis=1)
    return cKDTree(cloud),cKDTree(cloud[~is_battery]),cKDTree(cloud[is_battery])


def report_targets(folder,report,target):
    T=from_wxyz(target)
    Tz=T[:3,2]
    center=T[:3,3]+report['pad_local_axis_center_m']*Tz
    half_width=report['outer_shell_width_m']*.5
    W=np.array([center+T[:3,0]*half_width,center-T[:3,0]*half_width])
    annotation={}
    for label,dest in [('left',LEFT),('right',RIGHT),('rear',REAR/'rear_low')]:
        row=records(dest)[1]
        meta=read(dest/'manifest.json')['devices']['camera']
        k=camera_model(meta['rgb'])
        cam=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        coords=(W-cam[:3,3])@cam[:3,:3]
        uv=cv2.projectPoints(coords,np.zeros(3),np.zeros(3),*k)[0].reshape(-1,2)
        im=cv2.imread(str(dest/row['rgb_file']))
        ids=(0,) if label=='left' else (1,) if label=='right' else (0,1)
        for i in ids:
            point=tuple(np.rint(uv[i]).astype(int))
            cv2.circle(im,point,10,(5,5,5),4,cv2.LINE_AA)
            cv2.drawMarker(im,point,(0,225,255),cv2.MARKER_CROSS,19,2,cv2.LINE_AA)
            text='Projected left pad center' if i==0 else 'Projected right pad center'
            s=(point[0]+16,point[1]-14) if label!='rear' or i==1 else (max(4,point[0]-190),point[1]-23)
            cv2.putText(im,text,s,cv2.FONT_HERSHEY_SIMPLEX,.53,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(im,text,s,cv2.FONT_HERSHEY_SIMPLEX,.53,(0,225,255),1,cv2.LINE_AA)
        cv2.imwrite(str(folder/f'{label}_contact_projection.png'),im)
        annotation[label]=np.round(uv,2).tolist()
    return dict(center_world_mm=(center*1000).tolist(),contacts_world_mm=(W*1000).tolist(),projection_px=annotation)


if __name__=='__main__':
    from air3s_opposite_latch_clearance import point_distance
    report,cloud=geometry()
    full,fixture,bat=trees_for_geometry(report,cloud)
    print(json.dumps(report,indent=2))
    OUT.mkdir(exist_ok=True)
    (OUT/'geometry.json').write_text(json.dumps(report,indent=2)+'\n')
    np.save(OUT/'scene.npy',cloud)
    for x in (.169,.173,.177,.181,.185):
        for z in (.058,.061,.064,.067):
            T=pose(x,report['shell_midpoint_y_m'],z,report['yaw_deg'],report['pitch_deg'])
            g=np.array([point_distance(full,T,*b) for b in BOXES])*1000.
            print('candidate',x,z,'palm/fingers mm',np.round(g,1).tolist())
