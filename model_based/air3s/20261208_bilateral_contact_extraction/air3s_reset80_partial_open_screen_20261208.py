"""Screen a smaller opening while retaining the current 80 mm placement."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED,minimum_distances
from air3s_reset80_screen_mirrored_grasp_20261208 import project_pose,DATA,MIRROR

OUT=Path('/tmp/air3s-reset80-partial-open-screen-20261208')


def main():
    geometry=json.loads((DATA/'review.json').read_text())['geometry']
    mirrored=json.loads(MIRROR.read_text())
    pairs=np.array([mirrored['left_measured_world_mm'],mirrored['right_mirrored_world_mm']])*.001
    midpoint=pairs.mean(axis=0)
    cloud=np.load(DATA/'current_cloud.npy')
    relevant=cloud[np.all((cloud>=[.095,-.724,.030])&(cloud<=[.242,-.570,.130]),axis=1)]
    lateral=(relevant-midpoint)@np.asarray(mirrored['symmetry_normal'])
    axial=(relevant-midpoint)@np.asarray(geometry['guide_forward_unit'])
    is_shell=(abs(lateral)<.028)&(relevant[:,2]>.041)&(relevant[:,2]<.087)&(axial>-.022)&(axial<.047)
    result={}
    for u in (.15,.25,.35):
        boxes=OPEN[3:]*(1-u)+CLOSED*u
        candidates=[]
        for advance,dy,dz,dyaw,droll in product((.011,.015,.019),(-.001,0.,.001),(-.002,0.,.002),
                                               (-1.5,0.,1.5),(-1.5,0.,1.5)):
            T=project_pose(midpoint+[0.,dy,dz],geometry['body_yaw_deg']+dyaw,geometry['body_pitch_deg'],
                           -2.89+droll,[0.,0.,advance])
            coords=(relevant-T[:3,3])@T[:3,:3]
            fingers=minimum_distances(coords,boxes)
            palm=minimum_distances(coords,OPEN[:3])
            c=np.array([min(palm),min(fingers[:3]),min(fingers[3:])])
            closure=None
            if min(c-[5.5,3.2,3.2])>=0.:
                closure=float(min(minimum_distances(coords[~is_shell], OPEN[3:]*(1-t)+CLOSED*t).min()
                                  for t in np.linspace(u,1.,5)))
            candidates.append(dict(tcp=T.tolist(),before_close_mm=c.tolist(),closing_fixture_mm=closure,
                                   score_mm=float(min(c-[5.5,3.2,3.2]))))
        candidates.sort(key=lambda row:-row['score_mm'])
        result[str(u)]=dict(tested=len(candidates),
                           passing_open=sum(row['closing_fixture_mm'] is not None for row in candidates),
                           passing_both=sum(row['closing_fixture_mm'] is not None and row['closing_fixture_mm']>=6.
                                            for row in candidates),best=candidates[0])
    OUT.mkdir(exist_ok=True)
    note='Interpolation between two measured finger envelopes represents a geometric sensitivity test. Intermediate Robotiq openings were not commanded or measured.'
    (OUT/'partial_open_screen.json').write_text(json.dumps(dict(openings=result,scope=note),indent=2)+'\n')
    for u,r in result.items():
        print(u,r['tested'],r['passing_open'],r['passing_both'],np.round(r['best']['before_close_mm'],2),flush=True)


if __name__=='__main__':
    main()
