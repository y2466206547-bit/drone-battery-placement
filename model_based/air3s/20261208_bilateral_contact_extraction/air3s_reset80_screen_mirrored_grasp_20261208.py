"""Evaluate physical jaw poses centred on the mirrored shell contact pair."""
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_regrasp_space_20261208 import pose


ROOT=Path('..')
DATA=Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT=Path('/tmp/air3s-reset80-mirrored-grasp-screen-20261208')
MIRROR=ROOT/'real_robot_data/commissioning/20261208T075253.613042Z/mirror_contact_review.json'


def project_pose(center, yaw, pitch, roll, pad_offset):
    T=pose(*center,yaw,pitch,roll)
    T[:3,3]+=T[:3,:3]@pad_offset
    return T


def main():
    record=json.loads(MIRROR.read_text())
    g=json.loads((DATA/'review.json').read_text())['geometry']
    pairs=np.array([record['left_measured_world_mm'],record['right_mirrored_world_mm']])*.001
    mid=pairs.mean(axis=0)
    cloud=np.load(DATA/'current_cloud.npy')
    near=cloud[np.all((cloud>=[-.017,-.741,-.012])&(cloud<=[.253,-.534,.191]),axis=1)]
    lateral=(near-mid)@np.asarray(record['symmetry_normal'])
    f=np.asarray(g['guide_forward_unit'])
    x=(near-mid)@f
    shell=(np.abs(lateral)<.028)&(near[:,2]>.041)&(near[:,2]<.087)&(x>-.022)&(x<.047)
    occupied=cKDTree(near)
    fixed=cKDTree(near[~shell])
    yaw=g['body_yaw_deg']
    pitch=g['body_pitch_deg']
    roll=float(np.rad2deg(np.arcsin(record['symmetry_normal'][2])))
    trials=[]
    for advance,dz,dy,dyaw,dpitch,droll in product((.012,.015,.018),(-.002,0.,.002),(-.0015,0.,.0015),
                                                   (-2.,0.,2.),(-1.,0.,1.),(-2.,0.,2.)):
        contact=mid+np.array([0.,dy,dz])
        T=project_pose(contact,yaw+dyaw,pitch+dpitch,roll+droll,[0.,0.,advance])
        a=np.array([point_distance(occupied,T,*b,ceiling=.030)*1000. for b in OPEN])
        margin=np.array([min(a[:3]),min(a[3:6]),min(a[6:])])
        # Rotation changes how a pair of contacts fits on the two opposing pad
        # planes. Keep a bounded centre and avoid mixing in the unlock noses.
        local=(pairs-T[:3,3])@T[:3,:3]
        closure=None
        if min(margin-[5.5,3.2,3.2])>=0.:
            closure=min(point_distance(fixed,T,*b,ceiling=.030)*1000.
                        for u in np.linspace(0.,1.,5) for b in OPEN[3:]*(1-u)+CLOSED*u)
        trials.append(dict(tcp=T.tolist(),open_gaps_mm=margin.tolist(),closure_fixture_mm=closure,
                           contact_points_tool_mm=(local*1000.).tolist(),score_mm=float(min(margin[1:]))))
    trials.sort(key=lambda row:-row['score_mm'])
    viable=[t for t in trials if t['closure_fixture_mm'] is not None]
    result=dict(total=len(trials),passing_open=len(viable),
                passing_open_and_closure=sum(t['closure_fixture_mm']>=6. for t in viable),
                best=trials[:10],measured_pair_world_mm=(pairs*1000.).tolist(),
                intended_roll_deg=roll)
    OUT.mkdir(exist_ok=True)
    (OUT/'screen.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='best'},flush=True)
    print(trials[0],flush=True)


if __name__=='__main__':
    main()
