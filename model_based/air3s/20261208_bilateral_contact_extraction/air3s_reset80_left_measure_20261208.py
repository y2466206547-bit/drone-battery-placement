"""Fit the new supported battery's left flank and upper surface from native depth."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_new_station_align_20261208 import ARCHIVE,read,records
from air3s_regrasp_observation_20261208 import GUIDE,HAND
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

REAR=ARCHIVE/'20261208T071045.149817Z'
UP=np.array([0.,0.,1.])
ACROSS=np.cross(UP,GUIDE)


def masked_points(meta,k,depth,poly):
    integer=np.asarray(poly,np.int32)
    rect=cv2.boundingRect(integer)
    points=NativeDepthRegion(meta,k,rect).points(depth)[0]
    if not len(points):
        return points
    uv=cv2.projectPoints(points,np.zeros(3),np.zeros(3),*k)[0].reshape(-1,2)
    x,y,w,h=rect
    mask=np.zeros((h+1,w+1),np.uint8)
    cv2.fillPoly(mask,[integer-[x,y]],1)
    idx=np.rint(uv-[x,y]).astype(int)
    return points[mask[idx[:,1],idx[:,0]]>0]


def fit_plane_world(points,tf):
    m=plane_summary(points)
    if not m:
        return None
    w=points@tf[:3,:3].T+tf[:3,3]*1000.
    center=np.median(w,axis=0)
    n=tf[:3,:3]@m['normal_color']
    res=w-center
    m.update(center_world_mm=center.tolist(),normal_world=n.tolist(),
             robust_axial_span_mm=float(np.quantile(res@GUIDE,.91)-np.quantile(res@GUIDE,.09)),
             robust_vertical_span_mm=float(np.quantile(res@UP,.91)-np.quantile(res@UP,.09)),
             world_z_q05_q95_mm=np.quantile(w[:,2],[.05,.95]).tolist())
    return m


def inspect(folder,top,flank,lower):
    meta=read(folder/'manifest.json')['devices']['camera']
    k=camera_model(meta['rgb'])
    expected=read(REAR/'support_observation.json')
    tail=np.asarray(expected['after_button_world_mm'])
    measurements=[]
    for row in records(folder):
        tf=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        depth=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        fits={}
        for name,poly in [('top',top),('flank',flank),('lower',lower)]:
            cam=masked_points(meta,k,depth,poly)
            cam=cam[(cam[:,2]>175.)&(cam[:,2]<355.)]
            world=cam@tf[:3,:3].T+tf[:3,3]*1000.
            # These marked surfaces are on the visible exposed shell.
            bounds=(world[:,0]>=tail[0]-1.)&(world[:,0]<=tail[0]+83.)&(world[:,2]>26.)&(world[:,2]<107.)
            fits[name]=fit_plane_world(cam[bounds],tf)
            if fits[name] is not None:
                w=world[bounds]
                fits[name]['observed_surface_quantiles_mm']=np.quantile(w,[.1,.5,.9],axis=0).tolist()
                n=np.asarray(fits[name]['normal_world'])
                if name=='top':
                    n*=np.sign(n[2])
                    fits[name]['pitch_along_nominal_guide_deg']=float(np.rad2deg(np.arctan2(-n@GUIDE,n@UP)))
        measurements.append(dict(file=row['rgb_file'],**fits))
    acceptable=[m['top'] for m in measurements if m['top'] and m['top']['fraction_within_3mm']>=.68 and m['top']['robust_axial_span_mm']>=25.]
    top_pitch=[m['pitch_along_nominal_guide_deg'] for m in acceptable]
    support=[m['lower'] for m in measurements if m['lower'] and m['lower']['fraction_within_3mm']>=.60]
    return dict(tail_button_world_mm=tail.tolist(),top_pitch_candidates_deg=top_pitch,
                median_top_pitch_along_guide_deg=float(np.median(top_pitch)) if top_pitch else None,
                lower_patch_median_world_mm=np.median([m['center_world_mm'] for m in support],axis=0).tolist() if support else None,
                lower_patch_credible_frames=len(support),left_flank_measurements=measurements,
                reference_rear=str(REAR),scope='Surface bounds are based on marked visible patches. The opposite underside and a complete moving-finger gap are not measured by this image alone.')


def poly(values):
    return np.array(values,np.int32).reshape(-1,2)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--top',type=int,nargs='+',required=True)
    ap.add_argument('--flank',type=int,nargs='+',required=True)
    ap.add_argument('--lower',type=int,nargs='+',required=True)
    args=ap.parse_args()
    patches=[poly(x) for x in (args.top,args.flank,args.lower)]
    measured=inspect(args.folder,*patches)
    measured['polygons_uv']={label:p.tolist() for label,p in zip(('top','flank','lower'),patches)}
    image=cv2.imread(str(args.folder/'rgb/002.png'))
    for polygon,color in zip(patches,((0,224,255),(85,222,0),(0,136,255))):
        cv2.polylines(image,[polygon],True,color,2,cv2.LINE_AA)
    cv2.imwrite(str(args.folder/'left_measurement_patches.png'),image)
    (args.folder/'left_measurement.json').write_text(json.dumps(measured,indent=2)+'\n')
    print(json.dumps({k:v for k,v in measured.items() if k!='left_flank_measurements'},indent=2))
    for row in measured['left_flank_measurements']:
        print(row['file'],{key:None if row[key] is None else [row[key]['fraction_within_3mm'],
                           row[key]['robust_axial_span_mm'],row[key]['world_z_q05_q95_mm']]
                           for key in ('top','flank','lower')})
