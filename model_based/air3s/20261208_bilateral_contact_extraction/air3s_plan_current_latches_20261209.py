"""Plan Air 3S latch contact from the current two observed pressure faces."""
import numpy as np
from flexivrdk import Model
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_modelbased_bilateral_repeat_plan_20261208 import tool_calibration
from air3s_new_station_align_20261208 import (
    HAND_EYE,LIMITS,RESOURCE,UP,ordinary_start,read)
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance,sample_poses
from air3s_prepare_for_guided_insertion_plan import observe,reserve,tool_parts
from policy.deployment.hand_eye import from_wxyz,inverse,require_horizontal_guide_alignment
from teaching.check_table_depth import NativeDepthRegion,camera_model
from air3s_repeat_guide_registration_20261209 import registration
from air3s_current_latch_geometry import solve

def plan(arm, capture, cycle_start, observations):
    robot=arm.robot
    start,q0=ordinary_start(arm,capture)
    limits=read(LIMITS)
    h=np.array(read(HAND_EYE)['T_camera_to_gripper'])
    _,observed=registration(capture)
    current_rear=np.asarray(observed['guide_datum_world_m'])
    axis=np.asarray(observed['guide_forward_world'])
    across=np.cross(UP,axis)
    R=np.column_stack((across,UP,axis))
    contact=solve(observations,cycle_start,observed)
    axial_mm,height_mm,overlap_mm=(contact[k] for k in ('axial_mm','height_mm','common_contact_radius_mm'))
    contact_tool=tool_calibration(h)
    lateral_goal=contact['lateral_center_mm']*.001
    guide_lateral=float(current_rear@across)
    if abs(lateral_goal-guide_lateral)>.0028:
        raise RuntimeError('Two latch faces do not agree with the center returned by the current body image')
    # Current body and contact pairs both constrain the transverse datum.
    lateral_goal=np.clip(lateral_goal,guide_lateral-.0007,guide_lateral+.0007)
    p_contact=(axial_mm*.001)*axis+lateral_goal*across+(height_mm*.001)*UP
    goal=np.r_[p_contact-R@np.array([0.,contact_tool[1],contact_tool[2]]),
               Rotation.from_matrix(R).as_quat()[[3,0,1,2]]]
    pull=goal.copy()
    pull[:3]-=.050*axis
    guide={'guide_forward_world':axis.tolist(),'guide_datum_world_m':current_rear.tolist()}
    for end in (start,goal,pull):
        require_horizontal_guide_alignment(end,guide,limits)
    extent=float((goal[:3]-start[:3])@axis)
    if not .038<extent<.069 or abs(goal[2]-start[2])>.007:
        raise RuntimeError(f'Forward grasp estimate is outside the checked fixture range ({extent*1000.:.1f} mm)')

    side_captures=[(observations.parent/face['capture']).resolve() for face in contact['observations'].values()]
    sources=dict.fromkeys([capture,*side_captures])
    tree=cKDTree(np.vstack([observe(d,h) for d in sources]))
    geometry,links=load_geometry(RESOURCE)
    offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias=from_wxyz(start)@inverse(forward(q0,geometry)[-1]@offset)
    if np.linalg.norm(bias[:3,3])>.008:
        raise RuntimeError('Tool geometry differs from measured start')
    model=Model(robot)
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    q=q0.copy()
    prev=start
    route=[]
    for name,point in (('approach',goal),('extract',pull)):
        minimum=np.full(3,np.inf)
        for pose in (prev,*sample_poses(prev,point)):
            ok,sol=model.reachable(pose.tolist(),q.tolist(),False)
            if not ok or np.max(abs(np.asarray(sol)-q))>np.deg2rad(3.5):
                raise RuntimeError(f'Joint branch discontinuity during {name}')
            q=np.asarray(sol)
            frames=[bias@link for link in forward(q,geometry)]
            current=np.array([min(point_distance(tree,frames[-1]@offset,*part) for part in tool_parts)*1000.,
                min(point_distance(tree,tf,*bounds) for tf,bounds in zip(frames,links))*1000.,reserve(q,qlimits)])
            minimum=np.minimum(minimum,current)
            if min(current-[3.2,22.,5.])<0.:
                raise RuntimeError(f'{name}: insufficient margin {minimum.round(2)} near {pose[:3].round(4)}')
        route.append(dict(name=name,goal=point.tolist(),minimum_clearances=minimum.tolist(),joint_goal=q.tolist()))
        prev=point

    return dict(start_tcp=start.tolist(),start_q=q0.tolist(),capture=str(capture),guide=guide,current_registration=observed,route=route,
                latch_geometry_source='current_paired_latch_rgbd',latch_geometry=contact,
                current_rear_landmarks_uv=observed['matched_rear_pixels'][:4],contact_xyz_m=p_contact.tolist(),
                pad_contact_axial_mm=axial_mm,pad_contact_height_mm=height_mm,pad_joint_overlap_radius_mm=overlap_mm,
                tip_contact_from_tcp_mm=(contact_tool*1000.).tolist(),
                approach_axial_mm=extent*1000.,grasp_target_raw=154,travel_after_closing_mm=50.)


def main():
    import argparse
    import json
    from pathlib import Path

    from air3s_unlock_hold_20261208 import execute
    from teaching.devices import Flexiv

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preparation',type=Path,help='Current aligned rear RGB-D with device readback')
    parser.add_argument('--cycle-start',type=Path,required=True,help='Rear capture taken at the start of this cycle')
    parser.add_argument('--latch-observations',type=Path,required=True,help='Capture folders and RGB polygons for this cycle')
    parser.add_argument('--execute',action='store_true',help='Approach and close once the current plan passes')
    args=parser.parse_args()
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    report=plan(arm,args.preparation,args.cycle_start,args.latch_observations)
    print(json.dumps(report,indent=2),flush=True)
    if args.execute:
        execute(arm,report,args.preparation)


if __name__=='__main__':
    main()
