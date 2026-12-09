"""Measure the refreshed right flank and screen lower broad-pad candidates."""
import json
from pathlib import Path
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from air3s_new_station_align_20261208 import ARCHIVE,read
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_observation_20261208 import HAND
from air3s_regrasp_right_oblique_20261208 import repeated_photo_cloud
from air3s_reset80_grasp_geometry_20261208 import measure
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_space_20261208 import pose as tmp_matrix

LEFT=ARCHIVE/'20261208T071623.130418Z'
REAR=ARCHIVE/'20261208T071045.149817Z'
RIGHT=Path('/tmp/air3s-reset80-right-check-20261208/20261208T072805.417877Z')
RETURN=Path('/tmp/air3s-reset80-return-from-left-20261208/20261208T072238.331485Z')
OUT=Path('/tmp/air3s-reset80-current-clearance-20261208')


def matrix(x,y,z,yaw,pitch,roll):
    # The print fingers close on the battery lateral axis.
    return tmp_matrix(x,y,z,yaw,pitch,roll)


def screen(geom,cloud):
    segments=[]
    fused=cKDTree(cloud)
    F=np.array(geom['current_frame'])
    local=(cloud-F[:3,3])@F[:3,:3]
    # The guide, screws and frame below the battery are kept as obstacles.
    # Intentional outside-shell contact points are treated separately.
    tail=np.array(geom['rear_center_mm'])
    shell=(np.all((cloud>=np.array([tail[0]-8,tail[1]-35,36])*.001)&
                  (cloud<=np.array([tail[0]+84,tail[1]+35,94])*.001),axis=1)
           & (np.abs(local[:,0]+.008)<.036))
    excluded=cKDTree(cloud[~shell])
    x0,centre,z=geom['preliminary_pad_center_mm']
    initial=geom['body_yaw_deg']
    for tcp_x,dy,yawdelta,pitch,roll,zz in product((x0+15.,x0+12.,x0+7.,x0+2.),
              (-1.3,0.,1.3,2.5),(-.7,0.,1.4,2.7),(.3,1.1,1.9),(0.,-1.5),(z+.1,z+1.7,z+3.0)):
        trans=matrix(tcp_x*.001,(centre+dy)*.001,zz*.001,initial+yawdelta,pitch,roll)
        clearance=[point_distance(fused,trans,*bb,ceiling=.025)*1000. for bb in OPEN]
        if min(clearance[3:])<2.8 or min(clearance[:3])<5.0:
            continue
        fixed=np.inf
        for u in (0.,.3,.65,1.):
            fixed=min(fixed,*(point_distance(excluded,trans,*bb,ceiling=.025)*1000.
                              for bb in OPEN[3:]*(1-u)+CLOSED*u))
        contact=trans[:3,3]-.015*trans[:3,2]
        merit=min(min(clearance[3:]),fixed/3.,min(clearance[:3])/2.2)-.19*abs(contact[0]*1000-x0)-.17*abs(contact[2]*1000-z)
        segments.append(dict(tcp=trans.tolist(),xyz_mm=[tcp_x,centre+dy,zz],yaw_deg=initial+yawdelta,pitch_deg=pitch,
                             roll_deg=roll,open_finger_mm=float(min(clearance[3:])),tool_body_mm=float(min(clearance[:3])),
                             fixture_close_gap_mm=float(fixed),predicted_contact_world_mm=(contact*1000.).tolist(),merit=float(merit)))
    return sorted(segments,key=lambda x:-x['merit'])


def main():
    geo=measure()
    right=repeated_photo_cloud(RIGHT/'right')
    left=repeated_photo_cloud(LEFT)
    rear=observe(REAR,HAND)
    position=np.array(geo['current_frame'])
    local=(right-position[:3,3])@position[:3,:3]
    # Check the observed right-side strips by axial and world vertical bands.
    zones={}
    for xa,xb in ((156,166),(166,177),(177,191)):
        for za,zb in ((44,54),(54,62),(62,72),(72,84)):
            keep=(right[:,0]>=xa*.001)&(right[:,0]<xb*.001)&(right[:,2]>=za*.001)&(right[:,2]<zb*.001)&(
                local[:,0]<-.022)&(local[:,0]>-.044)
            zones[f'X{xa}-{xb}_Z{za}-{zb}']=dict(points=int(keep.sum()),
                        median_world_mm=(np.median(right[keep],axis=0)*1000.).tolist() if keep.any() else None)
    # Use the freshly viewed workcell and the latest rear comparison, with no
    # parked battery points from the previous 85 mm position.
    cloud=np.vstack((right,left,rear,observe(RETURN,HAND)))
    OUT.mkdir(exist_ok=True)
    np.save(OUT/'current_cloud.npy',cloud)
    basic=dict(geometry=geo,right_support_by_band=zones,
               note='Point counts establish coverage of measured surfaces, not a physical contact verification.')
    (OUT/'review.json').write_text(json.dumps(basic,indent=2)+'\n')
    print('RIGHT_COVERAGE',json.dumps(zones),flush=True)
    opts=screen(geo,cloud)
    (OUT/'candidate_poses.json').write_text(json.dumps(opts[:56],indent=2)+'\n')
    for c in opts[:8]:
        print('CANDIDATE', {x:c[x] for x in ('xyz_mm','yaw_deg','pitch_deg','roll_deg','open_finger_mm',
                     'tool_body_mm','fixture_close_gap_mm','predicted_contact_world_mm')},flush=True)


if __name__=='__main__':
    main()
