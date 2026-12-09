"""Localize the supported battery from stationary, registered RGB-D frames."""
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import SUPPORT,IN_PLACE_VIEWS,PULL,ARCHIVE,HAND_EYE
from air3s_new_station_align_20261208 import read,records
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_geometry_20261208 import derive,observe_frame,CURRENT
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

LEFT=ARCHIVE/'20261208T053314.472693Z'
GUIDE=np.asarray(read(PULL/'plan.json')['guide']['guide_forward_world'])
SIDE=np.cross([0.,0.,1.],GUIDE)
UP=np.array([0.,0.,1.])
HAND=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
# Interior patches on the side with the vents and on the top beside the label.
SIDE_PATCH=np.array([[504,458],[538,395],[567,396],[536,455],[516,480]],np.int32)
TOP_PATCH=np.array([[552,495],[583,418],[591,433],[566,503]],np.int32)
SEAM=np.array([[530,502],[583,398]])


def region_points(meta,row,folder,poly):
    model=camera_model(meta['rgb'])
    d=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
    points=NativeDepthRegion(meta,model,cv2.boundingRect(poly)).points(d)[0]
    uv=cv2.projectPoints(points,np.zeros(3),np.zeros(3),*model)[0].reshape(-1,2)
    mask=np.zeros((meta['rgb']['profile']['height'],meta['rgb']['profile']['width']),np.uint8)
    cv2.fillConvexPoly(mask,poly,1)
    xy=np.rint(uv).astype(int)
    return points[mask[xy[:,1],xy[:,0]]==1]


def side_report():
    meta=read(LEFT/'manifest.json')['devices']['camera']
    model=camera_model(meta['rgb'])
    rows=[]
    for row in records(LEFT):
        cam=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        results={}
        for key,polygon in [('flank',SIDE_PATCH),('top',TOP_PATCH)]:
            raw=region_points(meta,row,LEFT,polygon)
            fit=plane_summary(raw)
            world=raw@cam[:3,:3].T+cam[:3,3]*1000.
            fit.update(normal_world=(cam[:3,:3]@fit['normal_color']).tolist(),
                       spread_world_mm=np.diff(np.quantile(world,[.08,.92],axis=0),axis=0)[0].tolist(),
                       center_world_mm=np.median(world,axis=0).tolist())
            results[key]=fit
        n=np.asarray(results['flank']['normal_color'])
        rays=rays_for_pixels(SEAM,model)
        sp=rays*(results['flank']['optical_axis_z_mm']*n[2]/(rays@n))[:,None]
        seam=sp@cam[:3,:3].T+cam[:3,3]*1000.
        axis=np.cross(results['top']['normal_world'],results['flank']['normal_world'])
        axis*=np.sign(axis@GUIDE)
        axis/=np.linalg.norm(axis)
        results.update(axis=axis.tolist(),seam_world=seam.tolist())
        rows.append(results)
    return rows


def geometry():
    refs,rear=derive()
    side=side_report()
    current=[]
    for d in rear:
        t=np.asarray(d['pose'])
        current.append((t[:3,3],t[:3,2],t[:3,0]))
    tail=np.median([x[0] for x in current],axis=0)
    # The power button is off the battery center; use paired outer edges in the rear view.
    meta=read(SUPPORT/'manifest.json')['devices']['camera']
    rear_model=camera_model(meta['rgb'])
    center=[]
    width=[]
    for row in records(SUPPORT):
        _,face,_=observe_frame(SUPPORT,row,row['tcp_pose_m_wxyz'],CURRENT,HAND)
        tf=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        n=np.asarray(face['normal_color'])
        r=rays_for_pixels([(285,445),(388,445),(282,438),(393,438)],rear_model)
        points=r*(face['optical_axis_z_mm']*n[2]/(r@n))[:,None]
        w=points@tf[:3,:3].T+tf[:3,3]*1000.
        center.append(np.mean(w,axis=0))
        width.extend([np.linalg.norm(w[k+1]-w[k]) for k in (0,2)])
    return dict(refs=refs,rear=rear,left=side,tail_world_mm=(tail*1000).tolist(),
                centered_tail_mm=np.median(center,axis=0).tolist(),rear_visible_spans_mm=width)


if __name__=='__main__':
    out=geometry()
    with open('/tmp/air3s_regrasp_observation_20261208.json','w') as stream:
        json.dump(out,stream,indent=2)
    print('tail button mm',out['tail_world_mm'],'center mm',out['centered_tail_mm'],'rear widths mm',out['rear_visible_spans_mm'])
    for r in out['left']:
        print('side axis',np.round(r['axis'],4),'seam delta mm',np.diff(r['seam_world'],axis=0).round(1),
              'patch normals',[np.round(r[k]['normal_world'],3).tolist() for k in ('flank','top')],
              'inliers',[r[k]['fraction_within_3mm'] for k in ('flank','top')],
              'coverage',[np.round(r[k]['spread_world_mm'],0).tolist() for k in ('flank','top')])
