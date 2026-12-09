"""Screen broad-pad closure against bounds measured at open and demo closure."""
from itertools import product
import json

import numpy as np

from air3s_regrasp_threeview_approach_20261208 import OPEN_BOXES, GEOMETRY
from air3s_regrasp_threeview_geometry_20261208 import read,pose

# Two successful runs at 104/255 show the forward noses at |X|=26–35,
# Y=14–20 and Z=13–28 mm in the configured TCP; include surrounding extent.
CLOSED_POSITIVE=np.array([
    [[.019,-.032,-.072],[.056,.047,-.009]],
    [[.018,-.028,-.017],[.051,.039,.016]],
    [[.022,.002,.012],[.043,.026,.035]],
])
CLOSED=np.r_[CLOSED_POSITIVE,CLOSED_POSITIVE*np.array([-1.,1.,1.])[None,None,:]]
CLOSED[3:,:,0]=np.flip(CLOSED[3:,:,0],axis=1)

OPEN=OPEN_BOXES.copy()
# Use a separate small forward envelope. The wide pad and knuckle are
# upstream; the nose occupies the camera-observed protruding volume.
for index in (5,8):
    OPEN[index,0,1]=-.008
    OPEN[index,1,1]=.029

def minimum_distances(local,boxes):
    values=[]
    for lo,hi in boxes:
        delta=np.maximum(np.maximum(lo-local,local-hi),0.)
        values.append(float(np.sqrt(np.min(np.einsum('ij,ij->i',delta,delta)))*1000.))
    return np.array(values)


def test_locations():
    R=read(GEOMETRY/'geometry.json')
    cloud=np.load(GEOMETRY/'scene.npy')
    near=cloud[np.all((cloud>=[.097,-.721,.025])&(cloud<=[.239,-.574,.130]),axis=1)]
    grip=np.all((near>=[.145,-.676,.046])&(near<=[.195,-.608,.077]),axis=1)
    fixture=near[~grip]
    a=[]
    for x,y,z,pitch,yaw in product((.166,.169,.172,.175,.178,.181),
                                     (-.6442,-.6428,-.6414),
                                     (.053,.057,.061,.065,.069,.073),(.4,2.5,4.3),(-.5,.8)):
        T=pose(x,y,z,yaw,pitch)
        local=(near-T[:3,3])@T[:3,:3]
        f=(fixture-T[:3,3])@T[:3,:3]
        gaps=minimum_distances(local,OPEN[3:])
        if min(gaps)<2.8:
            continue
        palmpoints=cloud[np.all((cloud>=[-.006,-.725,-.021])&(cloud<=[.23,-.573,.19]),axis=1)]
        p=minimum_distances((palmpoints-T[:3,3])@T[:3,:3],OPEN[:3])
        if min(p)<5.:
            continue
        cs=[minimum_distances(f,(1.-u)*OPEN[3:]+u*CLOSED) for u in (0.,.30,.65,1.)]
        m=np.min(cs,axis=0)
        a.append(dict(x=x,y=y,z=z,pitch=pitch,yaw=yaw,open_margin_mm=gaps.tolist(),palm_gap_mm=p.tolist(),
                      close_margin_mm=m.tolist(),score=float(min(np.min(gaps),np.min(m)))))
    return sorted(a,key=lambda q:-q['score'])

if __name__=='__main__':
    a=test_locations()
    for row in a[:16]:
        print({k:(np.round(v,2).tolist() if isinstance(v,list) else v) for k,v in row.items()})
    (GEOMETRY/'closed_pad_screen.json').write_text(json.dumps(a[:40],indent=2)+'\n')
