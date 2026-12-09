"""A camera-based fine lateral correction at the open-jaw preparation standoff."""
from pathlib import Path
import json

from scipy.spatial import cKDTree
import numpy as np

import air3s_new_station_align_20261208 as align
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_prepare_for_guided_insertion_plan import observe,reserve,tool_parts
from policy.deployment.hand_eye import from_wxyz,inverse,require_horizontal_guide_alignment

PREP = Path('/tmp/air3s-new-station-align-20261208/20261208T033040.218503Z')

def main():
    align.CAPTURE=PREP
    r=align.read(PREP/'result.json')
    metadata=align.read(PREP/'manifest.json')['devices']
    readback=dict(robot_after=dict(tool=metadata['robot']['tool_readback'],
                                   tcp_pose_m_wxyz=r['tcp'],q_rad=r['q_rad']),
                  camera_serial=metadata['camera']['serial'])
    (PREP/'device_readback.json').write_text(json.dumps(readback,indent=2)+'\n')
    limits=align.read(align.LIMITS)
    arm=align.Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    start,q0=align.ordinary_start(arm)
    robot=arm.robot
    p=align.read(PREP/'plan.json')
    geom=p['geometry'].copy()
    post=align.read(PREP/'post_alignment_review.json')
    datum=np.array(post['post_rear_center_world_mm'])*.001
    geom['guide_datum_world_m']=datum.tolist()
    f=np.asarray(geom['guide_forward_world'])
    side=np.cross(align.UP,f)
    fit=require_horizontal_guide_alignment(np.r_[start[:3]+((datum-start[:3])@side)*side,start[3:]],geom,limits)
    shift=float((datum-start[:3])@side)
    if not .001<abs(shift)<.0035:
        raise RuntimeError(f'Camera-based lateral refinement is outside the allowed magnitude: {shift*1000.:.2f} mm')
    target=start.copy()
    target[:3]+=shift*side
    hand=np.asarray(align.read(align.HAND_EYE)['T_camera_to_gripper'])
    tree=cKDTree(observe(PREP,hand))
    robot_model=align.Model(robot)
    kin,links=load_geometry(align.RESOURCE)
    offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    correction=from_wxyz(start)@inverse(forward(q0,kin)[-1]@offset)
    joint_limits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    q=q0.copy()
    minima=np.full(3,np.inf)
    for u in np.linspace(0.,1.,11):
        pose=start+u*(target-start)
        if u:
            ok,sol=robot_model.reachable(pose.tolist(),q.tolist(),False)
            if not ok or np.max(abs(np.asarray(sol)-q))>np.deg2rad(.8):
                raise RuntimeError('Continuity check failed in fine alignment')
            q=np.asarray(sol)
        frames=[correction@item for item in forward(q,kin)]
        tool=frames[-1]@offset
        margins=(min(point_distance(tree,tool,*part) for part in tool_parts)*1000.,
                 min(point_distance(tree,frame,*part) for frame,part in zip(frames,links))*1000.,
                 reserve(q,joint_limits))
        minima=np.minimum(minima,margins)
        if min(minima-[12.,22.,5.])<0.:
            raise RuntimeError(f'Fine alignment did not clear the geometry and joint checks: {minima}')
    p.update(capture=str(PREP),geometry=geom,planned_alignment=fit,motion_space='cartesian',
             start_tcp=start.tolist(),start_q=q0.tolist(),route=[target.tolist()],target=target.tolist(),
             verification_roi=[275,285,123,104],margins=minima.tolist(),
             measured_lateral_refinement_mm=shift*1000.)
    p.pop('joint_target',None)
    print('REFINEMENT',round(shift*1000.,3),'mm, margins',minima.tolist(),flush=True)
    align.execute(arm,p,limits)

if __name__=='__main__':
    main()
