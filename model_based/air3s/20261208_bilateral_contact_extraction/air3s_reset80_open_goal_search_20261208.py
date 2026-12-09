"""Seek an open goal that keeps both estimated contact points on the working pads."""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree

from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from air3s_regrasp_space_20261208 import pose
from air3s_reset80_screen_mirrored_grasp_20261208 import DATA,MIRROR
from air3s_reset80_staged_camera_path_20261208 import repeated_photo_cloud

RUN=Path('../real_robot_data/commissioning/20261208T081217.554433Z')
OUT=Path('/tmp/air3s-reset80-open-goal-search-20261208')


def main():
    report=json.loads(MIRROR.read_text())
    points=np.asarray([report['left_measured_world_mm'],report['right_mirrored_world_mm']])*.001
    mid=points.mean(axis=0)
    data=np.load(DATA/'current_cloud.npy')
    extra=repeated_photo_cloud(RUN)
    # The newest shot is taken with the open gripper nearby. Only add the
    # exposed tail and forward airframe from it, away from the tool.
    patch=extra[np.all((extra>=[.181,-.724,.022])&(extra<=[.249,-.556,.112]),axis=1)]
    cloud=np.vstack([data,patch])
    tree=cKDTree(cloud)
    targets=[]
    limits=((.010,.021),(-.004,.004),(-.005,.005),(-7.,7.),(-2.,6.),(-8.,1.5))

    def goal(variables):
        forward,y,z,yaw,pitch,roll=variables
        T=pose(*mid,yaw,pitch,roll)
        T[:3,3]+=T[:3,:3]@np.array([y,z,forward])
        loc=(points-T[:3,3])@T[:3,:3]
        distances=np.array([point_distance(tree,T,*box,ceiling=.028)*1000. for box in OPEN])
        gaps=(float(min(distances[:3])),float(min(distances[3:6])),float(min(distances[6:])))
        # Both estimated contact points must remain in the longitudinal and
        # vertical working part of the broad pad. Limit edge-first contact.
        miss=1000.*max(0.,max(abs(loc[:,1]))-.006,max(abs(loc[:,2]+.015))-.007,
                       abs(np.mean(loc[:,0]))-.003,abs(np.diff(loc[:,2])[0])-.005)
        fitness=min(gaps[0]-5.5,gaps[1]-3.2,gaps[2]-3.2) - 2.*miss
        return fitness,T,loc,gaps

    for seed in (7,11):
        opt=differential_evolution(lambda x:-goal(x)[0],limits,seed=seed,popsize=10,maxiter=42,
                                   tol=.005,polish=True)
        score,T,contacts,clearance=goal(opt.x)
        record=dict(score_mm=score,parameters=opt.x.tolist(),tcp=T.tolist(),
                    target_local_mm=(contacts*1000.).tolist(),gaps_mm=list(clearance),
                    candidates=int(opt.nfev))
        targets.append(record)
    OUT.mkdir(exist_ok=True)
    output=dict(results=targets,minimum_gaps_mm=[5.5,3.2,3.2],
                scope='Search covers open arm endpoint only; trajectory is screened separately.')
    (OUT/'target_search.json').write_text(json.dumps(output,indent=2)+'\n')
    for found in targets:
        print('TARGET_CANDIDATE',found,flush=True)


if __name__=='__main__':
    main()
