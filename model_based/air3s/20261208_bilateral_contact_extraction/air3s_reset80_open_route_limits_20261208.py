"""Check approach route clearance separately from endpoint feasibility."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree

from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from air3s_regrasp_space_20261208 import pose as matrix
from air3s_bilateral_latch_photo_20261208 import pose as pack
from air3s_regrasp_threeview_approach_20261208 import from_wxyz
from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_right_oblique_20261208 import sample_path

DATA=Path('/tmp/air3s-reset80-current-clearance-20261208')
RUN=Path('../real_robot_data/commissioning/20261208T081217.554433Z')
OUT=Path('/tmp/air3s-reset80-open-route-limits-20261208')
EVIDENCE=Path('../real_robot_data/commissioning/20261208T075253.613042Z')


def read(path):
    return json.loads(path.read_text())


def inspect(ref, tree, goal, waypoints):
    current=ref
    smallest=np.full(3,np.inf)
    where=None
    for end in [*waypoints,goal]:
        for point in sample_path(current,end):
            T=from_wxyz(point)
            full=[point_distance(tree,T,*box,ceiling=.015)*1000. for box in OPEN]
            k=np.array([min(full[:3]),min(full[3:6]),min(full[6:])])
            if where is None or min(k-[5.5,3.2,3.2])<min(smallest-[5.5,3.2,3.2]):
                where=point.tolist()
            smallest=np.minimum(smallest,k)
        current=end
    return smallest,where


def main():
    state=read(RUN/'result.json')
    lab=read(RUN/'descent_visual_axis_check.json')
    pair=read(EVIDENCE/'mirror_contact_review.json')
    geom=read(DATA/'review.json')['geometry']
    start=np.array(state['tcp'])
    centre=np.array([pair['left_measured_world_mm'],pair['right_mirrored_world_mm']]).mean(axis=0)*.001
    old=np.load(DATA/'current_cloud.npy')
    scene=old[np.all((old>= [-.067,-.745,-.013]) & (old<=[.262,-.535,.176]),axis=1)]
    tree=cKDTree(scene)
    routes=[]
    for forward, dy, delta_yaw, da in product((.012,.015,.018),(-.002,0.,.002),(-1.0,0.,1.0),(-.5,.5)):
        T=matrix(*centre,geom['body_yaw_deg']+delta_yaw,lab['battery_pitch_deg']+da,-2.89)
        T[:3,3]+=T[:3,:3]@np.array([dy,0.,forward])
        goal=pack(T)
        lift=start.copy()
        lift[2]=.094
        above=goal.copy()
        above[2]=.094
        backed=start.copy()
        backed[0]=.117
        low=backed.copy()
        low[2]=goal[2]
        for name,via in (('direct',[]),('descend_at_goal',[lift,above]),('lower_before_advance',[backed,low])):
            gap,where=inspect(start,tree,goal,via)
            routes.append(dict(route=name,goal=goal.tolist(),min_gap_mm=gap.tolist(),
                               score_mm=float(min(gap-[5.5,3.2,3.2])),limiting_tcp=where))
    routes.sort(key=lambda route:-route['score_mm'])
    by_kind=defaultdict(list)
    for row in routes:
        by_kind[row['route']].append(row)
    report=dict(checked=len(routes),passing=sum(row['score_mm']>=0. for row in routes),
                best_by_kind={key:rows[0] for key,rows in by_kind.items()},
                threshold_mm=dict(palm=5.5,fingers=3.2),method='Open-jaw tool clearance only, sampling the entire segment.')
    OUT.mkdir(exist_ok=True)
    (OUT/'route_limits.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    main()
