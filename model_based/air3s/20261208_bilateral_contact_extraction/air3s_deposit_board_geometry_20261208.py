"""Locate the acrylic board and an empty footprint in registered stopped RGB-D."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_new_station_align_20261208 import HAND_EYE,read
from policy.deployment.hand_eye import from_wxyz,inverse
from teaching.check_table_depth import NativeDepthRegion,camera_model,rays_for_pixels


def records(folder):
    return [json.loads(s) for s in (folder/'camera.jsonl').read_text().splitlines()]


def clipped_cloud(folder,row,hand,rect):
    meta=read(folder/'manifest.json')['devices']['camera']
    model=camera_model(meta['rgb'])
    depth=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
    world=from_wxyz(row['tcp_pose_m_wxyz'])@hand
    xyz=NativeDepthRegion(meta,model,rect).points(depth)[0]
    uv=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),*model)[0].reshape(-1,2)
    return xyz@world[:3,:3].T+world[:3,3]*1000.,uv,world,model


def board(folder,polygon):
    hand=np.array(read(HAND_EYE)['T_camera_to_gripper'])
    grip=Path('../real_robot_data/commissioning/20261208T090137.767176Z/successful_rear_grip_reference.json')
    tool_body=inverse(np.array(read(grip)['T_battery_tcp_confirmed']))
    rows=records(folder)
    poly=np.asarray(polygon,dtype=np.int32)
    rect=cv2.boundingRect(poly)
    x,y,w,h=rect
    mask=np.zeros((h+1,w+1),np.uint8)
    cv2.fillPoly(mask,[poly-[x,y]],1)
    points=[]
    for row in rows:
        world,uv,cam,intr=clipped_cloud(folder,row,hand,rect)
        ip=np.rint(uv-[x,y]).astype(int)
        ip[:,0]=np.clip(ip[:,0],0,w)
        ip[:,1]=np.clip(ip[:,1],0,h)
        body=from_wxyz(row['tcp_pose_m_wxyz'])@tool_body
        body_points=(world-1000.*body[:3,3])@body[:3,:3]
        self_mask=np.all((body_points>[-37.,-35.,-12.])&(body_points<[37.,35.,131.]),axis=1)
        valid=(mask[ip[:,1],ip[:,0]]>0)&~self_mask
        points.append(world[valid])
    all_points=np.vstack(points)
    if len(all_points)<300:
        raise RuntimeError('Opaque board lacks registered depth')
    zz=all_points[:,2]
    # Restrict the fit to the clear strip above the held pack. The table's
    # grooves return depth behind the acrylic and the centre has IR dropouts.
    clear=[]
    for row in rows:
        world,_,_,_=clipped_cloud(folder,row,hand,(275,278,100,40))
        clear.append(world)
    upper=np.vstack(clear)
    hist,bins=np.histogram(upper[:,2],bins=np.arange(-37.,-3.,2.))
    idx=np.argmax(hist)
    z0=(bins[idx]+bins[idx+1])/2.
    flat=upper[abs(upper[:,2]-z0)<3.5]
    if len(flat)<200 or len(flat)<.45*len(upper):
        raise RuntimeError('Board top plane is not supported by current RGB-D')
    center=np.median(flat,axis=0)
    # The board lies on the horizontal workbench. Sparse slat returns in
    # this strip bias a free-normal fit and only supply the height prior.
    estimated_normal=np.linalg.svd(flat-flat.mean(axis=0),full_matrices=False)[2][-1]
    estimated_normal*=np.sign(estimated_normal[2])
    normal=np.array([0.,0.,1.])
    cam=from_wxyz(rows[1]['tcp_pose_m_wxyz'])@hand
    rays=rays_for_pixels(poly,intr)@cam[:3,:3].T
    start=cam[:3,3]*1000.
    corners=start+rays*((center-start)@normal/(rays@normal))[:,None]
    floor_z=lambda xy:float(center[2]-(xy-center[:2])@normal[:2]/normal[2])
    polygon_world=cv2.convexHull(corners[:,:2].astype('float32'))[:,0]
    grid=np.array(np.meshgrid(np.arange(corners[:,0].min()+2,corners[:,0].max(),4.),
                              np.arange(corners[:,1].min()+2,corners[:,1].max(),4.))).reshape(2,-1).T
    above=all_points[(all_points[:,2]>z0+7)&(all_points[:,2]<z0+145)]
    choice=[]
    occupied=cKDTree(above[:,:2]) if len(above) else None
    for query in grid:
        margin=float(cv2.pointPolygonTest(polygon_world,tuple(query),True))
        if margin<31.:
            continue
        distance=min(95.,float(occupied.query(query)[0])) if occupied is not None else 95.
        if distance<47.:
            continue
        local_count=np.sum(np.linalg.norm(flat[:,:2]-query,axis=1)<48.)
        if local_count<30:
            continue
        value=min(margin,distance*.8)
        choice.append((value,query,margin,distance,local_count))
    if not choice:
        raise RuntimeError('No verified separate battery footprint in the current board polygon')
    score,xy,margin,dist,local_count=max(choice,key=lambda row:row[0])
    return dict(target_board_xyz_mm=[float(xy[0]),float(xy[1]),floor_z(xy)],normal=normal.tolist(),
                corners_world_mm=corners.tolist(),board_polygon_px=poly.tolist(),board_points=len(flat),
                border_margin_mm=margin,other_object_distance_mm=dist,near_target_plane_depth_samples=int(local_count),
                center_depth_dropout=True,requires_contact_within_mm=13.,
                sparse_depth_fit_normal=estimated_normal.tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('capture',type=Path)
    p.add_argument('coords',type=int,nargs='+')
    a=p.parse_args()
    selected=board(a.capture,np.asarray(a.coords).reshape(-1,2))
    (a.capture/'board_target.json').write_text(json.dumps(selected,indent=2)+'\n')
    print(json.dumps(selected,indent=2))


if __name__=='__main__':
    main()
