"""Diagnose the broad-pad corridor using the current 80 mm scene and jaw envelopes."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_regrasp_space_20261208 import pose

DATA=Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT=Path('/tmp/air3s-reset80-regrasp-corridor-20261208')


def evaluate(cloud, prior):
    reference=np.asarray(prior['current_frame'])
    side=(cloud-reference[:3,3])@reference[:3,0]
    # Classify only the immediate shell as potential intended contact.
    shell=(np.all((cloud>=[.145,-.674,.042])&(cloud<=[.214,-.614,.095]),axis=1)
           &(np.abs(side+.008)<.031))
    # Separate measured objects outside the shell. Depth classification still
    # cannot prove the hidden lower right face is suitable as a contact target.
    all_tree=cKDTree(cloud)
    keep=cKDTree(cloud[~shell])
    rows=[]
    for x,z,dy,yaw,pitch in product(np.arange(.162,.189,.003),(.051,.055,.059,.063,.067),
                                    (-.002,-.001,0.,.001,.002),(-2.,0.,2.),(.7,1.92,3.1)):
        centre=-.6447+dy
        T=pose(x,centre,z,.46+yaw,pitch)
        c=[point_distance(all_tree,T,*box,ceiling=.025)*1000. for box in OPEN]
        right,left=min(c[6:]),min(c[3:6])
        contact=T[:3,3]-.013*T[:3,2]+.002*T[:3,1]
        if min(c[:3])<5.5:
            continue
        closure=np.inf
        for u in (0.,.25,.5,.75,1.):
            closure=min(closure,*(point_distance(keep,T,*box,ceiling=.025)*1000. for box in OPEN[3:]*(1-u)+CLOSED*u))
        rows.append(dict(x_mm=x*1000,y_mm=centre*1000,z_mm=z*1000,yaw_deg=.46+yaw,pitch_deg=pitch,
                         contact_proxy_world_mm=(contact*1000.).tolist(),open_left_mm=left,
                         open_right_mm=right,palm_mm=min(c[:3]),closure_external_margin_mm=closure,
                         score_mm=min(left,right,closure)))
    return sorted(rows,key=lambda x:-x['score_mm'])


if __name__=='__main__':
    evidence=json.loads((DATA/'review.json').read_text())
    cloud=np.load(DATA/'current_cloud.npy')
    rows=evaluate(cloud,evidence['geometry'])
    OUT.mkdir(exist_ok=True)
    report=dict(analysis_only=True,total=len(rows),passing_open=sum(min(v['open_left_mm'],v['open_right_mm'])>=3.2 for v in rows),
                passing_both=sum(min(v['open_left_mm'],v['open_right_mm'])>=3.2 and v['closure_external_margin_mm']>=6. for v in rows),
                best=rows[:15],note='Conservative envelope screen. The right lower contact patch is still unverified where depth is absent.')
    (OUT/'corridor.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='best'})
    print(rows[:2])
