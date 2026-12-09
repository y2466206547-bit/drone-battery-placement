"""Compare the successful demonstration TCP with the current battery geometry."""
import json
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_regrasp_observation_20261208 import HAND
from policy.deployment.hand_eye import from_wxyz
from teaching.check_table_depth import NativeDepthRegion,camera_model,plane_summary,rays_for_pixels

RUN=Path('data/battery_trials/old_extraction/20261206T081533.537895Z')
DATA=Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT=Path('/tmp/air3s-reset80-verified-demo-transfer-20261208')


def records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def nearest(rows,t):
    keys=[row['t_ns'] for row in rows]
    index=min(bisect_left(keys,t),len(keys)-1)
    return min(rows[max(0,index-1):index+1],key=lambda row:abs(row['t_ns']-t))


def intersect(ret, k, plane):
    q=rays_for_pixels(ret,k)
    n=np.array(plane['normal_color'])
    return q*(plane['offset_normal_mm']/(q@n))[:,None]*.001


def fit_body(cam,meta,frame):
    k=camera_model(meta['rgb'])
    depth=cv2.imread(str(RUN/cam['depth_file']),cv2.IMREAD_UNCHANGED)*cam['depth_mm_per_unit']
    patches=[NativeDepthRegion(meta,k,roi).points(depth)[0] for roi in ((313,352,41,35),(296,408,77,54))]
    top,tail=[plane_summary(points) for points in patches]
    for fitted, points in zip((top,tail),patches):
        if fitted is not None:
            fitted['offset_normal_mm']=float(np.median(points@fitted['normal_color']))

    if not top or not tail or min(top['fraction_within_3mm'],tail['fraction_within_3mm'])<.65:
        raise RuntimeError('Reference roof and tail depth require valid plane fits')
    points=intersect([(304,353),(292,378),(356,352),(371,378)],k,top)@frame[:3,:3].T+frame[:3,3]
    guide=((points[0]+points[2])-(points[1]+points[3]))*.5
    guide/=np.linalg.norm(guide)
    top_up=frame[:3,:3]@np.array(top['normal_color'])
    top_up*=np.sign(top_up[2])
    side=np.cross(top_up,guide)
    side/=np.linalg.norm(side)
    center=(intersect([(313,447)],k,tail)@frame[:3,:3].T+frame[:3,3])[0]
    world=np.eye(4)
    world[:3,:3]=np.column_stack([side,np.cross(guide,side),guide])
    world[:3,3]=center
    return world,top['fraction_within_3mm'],tail['fraction_within_3mm']


def main():
    events=records(RUN/'events.jsonl')
    camera=records(RUN/'camera.jsonl')
    arm=records(RUN/'robot.jsonl')
    release=next(row for row in events if row.get('phase')=='support_release_old' and row.get('action')=='open')
    get=next(row for row in events if row.get('phase')=='regrasp_old' and row.get('action')=='close')
    stable=next(row for row in events if row.get('checkpoint')=='stable_regrasp')
    actual=from_wxyz(nearest(arm,get['t_ns'])['tcp_pose_m_wxyz'])
    geom=json.loads((DATA/'review.json').read_text())['geometry']
    current=np.asarray(geom['current_frame'])
    meta=json.loads((RUN/'manifest.json').read_text())['devices']['camera']
    cloud=np.load(DATA/'current_cloud.npy')
    all_points=cKDTree(cloud)
    mid=np.asarray(geom['rear_center_mm'])*.001
    body=(cloud-mid)@current[:3,:3]
    shell=(np.abs(body[:,0])<.028)&(body[:,2]>-.008)&(body[:,2]<.066)&(cloud[:,2]>.041)&(cloud[:,2]<.092)
    fixed=cKDTree(cloud[~shell])
    samples=[]
    for dt in (1_650_000_000,1_800_000_000,1_950_000_000):
        cam=nearest(camera,release['t_ns']+dt)
        own=from_wxyz(nearest(arm,cam['t_ns'])['tcp_pose_m_wxyz'])
        reference,topq,tailq=fit_body(cam,meta,own@HAND)
        T=current@np.linalg.inv(reference)@actual
        gaps=np.array([point_distance(all_points,T,*box,ceiling=.030)*1000. for box in OPEN])
        close=min(point_distance(fixed,T,*box,ceiling=.030)*1000. for u in np.linspace(0.,1.,5) for box in OPEN[3:]*(1-u)+CLOSED*u)
        samples.append(dict(frame=cam['rgb_file'],top_inliers=topq,tail_inliers=tailq,predicted_world_tcp=T.tolist(),
                            model_open_mm=[float(min(gaps[:3])),float(min(gaps[3:6])),float(min(gaps[6:]))],
                            model_closure_fixture_mm=close,
                            demo_tcp_in_battery_frame=(np.linalg.inv(reference)@actual).tolist()))
    result=dict(recorded_successful_demo=str(RUN),recorded_held_raw=stable['position_raw'],fitted=samples,
                scope='Demonstration geometry transferred to current battery. Candidate calculation is offline and does not authorize motion.')
    OUT.mkdir(exist_ok=True)
    (OUT/'transfer.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(np.round(np.array(s['predicted_world_tcp'])[:3,3]*1000.,2).tolist(),
            [round(v,2) for v in s['model_open_mm']],round(s['model_closure_fixture_mm'],2)) for s in samples])


if __name__=='__main__':
    main()
