"""Check clearance around the measured exposed battery, with jaws open."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_new_station_align_20261208 import read,records
from air3s_regrasp_observation_20261208 import side_report,SUPPORT,LEFT,IN_PLACE_VIEWS,HAND,GUIDE
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_opposite_latch_clearance import point_distance
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

STAGE=Path('/tmp/air3s-regrasp-stage-20261208/20261208T054033.825391Z')
OPEN_BOXES=np.array([
    [[-.066,-.055,-.169],[.066,.110,-.045]],
    [[.034,-.033,-.070],[.068,.045,.035]],
    [[-.068,-.033,-.070],[-.034,.045,.035]],
    [[-.060,.038,-.102],[.060,.122,.031]],
])


def measure():
    meta=read(STAGE/'manifest.json')['devices']['camera']
    model=camera_model(meta['rgb'])
    tail_region=NativeDepthRegion(meta,model,(303,403,62,29))
    top_region=NativeDepthRegion(meta,model,(312,332,38,34))
    points=[(292,417),(380,417),(318,417),(308,326),(297,373),(352,326),(369,373)]
    rays=rays_for_pixels(points,model)
    results=[]
    side=side_report()
    ref=np.median([r['top']['normal_world'] for r in side],axis=0)
    point=np.median([r['top']['center_world_mm'] for r in side],axis=0)
    for row in records(STAGE):
        d=cv2.imread(str(STAGE/row['depth_file']),-1)*row['depth_mm_per_unit']
        T=from_wxyz(row['tcp_pose_m_wxyz'])@HAND
        tail,top=(plane_summary(r.points(d)[0]) for r in [tail_region,top_region])
        normals=[]
        worlds=[]
        top_world_n=None
        for q,selection in [(tail,slice(None,3)),(top,slice(3,None))]:
            n=np.array(q['normal_color'])
            if selection.start==3:
                n=T[:3,:3].T@ref
                intercept=(point-T[:3,3]*1000.)@ref
            else:
                intercept=q['optical_axis_z_mm']*n[2]
            p=rays[selection]*(intercept/(rays[selection]@n))[:,None]*.001
            worlds.append(p@T[:3,:3].T+T[:3,3])
            normals.append(T[:3,:3]@n)
        side=worlds[0][0]-worlds[0][1]
        side/=np.linalg.norm(side)
        top_up=normals[1]*np.sign(normals[1][2])
        if side[1]<0:
            side*=-1
        f=np.cross(side,top_up)
        f/=np.linalg.norm(f)
        mid=(worlds[1][:2]+worlds[1][2:])*.5
        edge_x=mid[0]-mid[1]
        edge_x/=np.linalg.norm(edge_x)
        tail_axis=normals[0]*np.sign(normals[0][0])
        item=dict(center=((worlds[0][0]+worlds[0][1])*.5).tolist(),button=worlds[0][2].tolist(),
                  supported_width_m=float(np.linalg.norm(worlds[0][0]-worlds[0][1])),
                  opposite_top_edges=worlds[1].tolist(),axis_from_top_edges=edge_x.tolist(),
                  axis_from_tail_plane=tail_axis.tolist(),axis_from_led_and_top=f.tolist(),
                  top_normal=top_up.tolist(),tail_quality=tail,top_quality=top)
        results.append(item)
    return results


def scenes():
    battery=[]
    fixtures=[]
    def segment(cloud):
        battery_region=np.all((cloud>=[.143,-.672,.033])&(cloud<=[.223,-.616,.093]),axis=1)
        return cloud[battery_region],cloud[~battery_region]
    for folder in (STAGE,SUPPORT,LEFT):
        a,b=segment(observe(folder,HAND))
        battery.append(a)
        fixtures.append(b)
    for folder in (IN_PLACE_VIEWS/'left/hd',IN_PLACE_VIEWS/'right/halt_hd'):
        cloud=observe(folder,HAND)
        existing_battery=np.all((cloud>=[.118,-.681,.027])&(cloud<=[.250,-.601,.116]),axis=1)
        fixtures.append(cloud[~existing_battery])
    return np.vstack(battery),np.vstack(fixtures)


def pose(x,y,z,yaw_deg,pitch_deg,roll_deg=0.):
    axes=Rotation.from_euler('ZYX',[yaw_deg,-pitch_deg,0.],degrees=True).as_matrix()
    T=np.eye(4)
    T[:3,:3]=axes[:,[1,2,0]]@Rotation.from_euler('z',roll_deg,degrees=True).as_matrix()
    T[:3,3]=[x,y,z]
    return T


if __name__=='__main__':
    measured=measure()
    print(json.dumps(measured,indent=2))
    battery,fixtures=scenes()
    trees=[cKDTree(candidate) for candidate in (battery,fixtures)]
    for yaw in (-6.,-3.,0.,2.):
        for x in (.107,.130,.154,.165,.174,.182):
            y=-.644+np.tan(np.deg2rad(yaw))*(x-.149)
            T=pose(x,y,.053,yaw,3.)
            d=[[round(point_distance(tree,T,*box)*1000,2) for box in OPEN_BOXES] for tree in trees]
            print(yaw,x,d)
    with open('/tmp/air3s_regrasp_space_20261208.json','w') as stream:
        json.dump(measured,stream,indent=2)
