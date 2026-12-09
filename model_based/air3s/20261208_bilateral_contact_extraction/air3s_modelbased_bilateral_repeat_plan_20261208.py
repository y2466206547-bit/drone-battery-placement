"""Calculate an Air 3S old-battery grasp from the current two latch surfaces."""
import json
from pathlib import Path

import cv2
import numpy as np
from flexivrdk import Model
from scipy.optimize import linprog
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation

from air3s_continuous_old_battery_plan import markers
from air3s_new_station_align_20261208 import (
    ARCHIVE,HAND_EYE,LIMITS,MOUNTED_SIDE,RESOURCE,UP,infer,ordinary_start,read,records)
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance,sample_poses
from air3s_prepare_for_guided_insertion_plan import observe,reserve,tool_parts
from policy.deployment.hand_eye import from_wxyz,inverse,require_horizontal_guide_alignment
from teaching.check_table_depth import NativeDepthRegion,camera_model
from teaching.devices import Flexiv

capture=Path('/tmp/air3s-live-scene-20261204/20261208T040405.398813Z')
first_start=ARCHIVE/'20261208T035556.813373Z'
successful=ARCHIVE/'20261207T135154.390167Z'
preparation=ARCHIVE/'20261208T035159.758107Z'
station=ARCHIVE/'20261208T033233.442542Z'
bilateral=ARCHIVE/'20261208T034339.066441Z'
output=Path('/tmp/air3s_modelbased_bilateral_repeat_plan_20261208.json')


def contact_cloud(folder,polygon,hand):
    metadata=read(folder/'manifest.json')['devices']['camera']
    color=camera_model(metadata['rgb'])
    contour=np.array(polygon,dtype=np.int32)
    roi=cv2.boundingRect(contour)
    region=NativeDepthRegion(metadata,color,roi)
    world=[]
    for row in records(folder):
        depth=cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        points=region.points(depth)[0]
        uv=cv2.projectPoints(points,np.zeros(3),np.zeros(3),*color)[0][:,0]
        select=np.array([cv2.pointPolygonTest(contour,(float(x),float(y)),False)>=0. for x,y in uv])
        if np.count_nonzero(select)<50:
            raise RuntimeError('A marked pad lacks current registered depth')
        camera=from_wxyz(row['tcp_pose_m_wxyz'])@hand
        world.append(points[select]@camera[:3,:3].T+camera[:3,3]*1000.)
    return world


def common_contact(left,right,axis):
    # Fit a common axial-height contact site inside the observed part of both pads.
    project=np.column_stack((axis,UP))
    sets=[points@project for points in (*left,*right)]
    constraints=[]
    for samples in sets:
        q=np.percentile(samples,[8,92],axis=0)
        interior=samples[np.all((samples>=q[0])&(samples<=q[1]),axis=1)]
        hull=ConvexHull(interior)
        for coeff in hull.equations:
            constraints.append([coeff[0],coeff[1],1.,-coeff[2]])
    A=np.array(constraints)
    fit=linprog([0.,0.,-1.],A_ub=A[:,:3],b_ub=A[:,3],
                bounds=[(None,None),(None,None),(0,None)],method='highs')
    if not fit.success or fit.x[2]<.15:
        raise RuntimeError('Both directly observed pad regions do not give a stable overlapping height and axial position')
    return fit.x


def tool_calibration(hand):
    # Transfer a geometric latch-to-button offset into a past known successful contact
    # to infer the fingertip contact relative to the configured TCP.
    left_pitch=read(MOUNTED_SIDE)['frames']
    delta=np.median([np.array(row['visible_press']['world_mm'])-row['tail_power']['world_mm']
                     for row in left_pitch],axis=0)
    key=markers(successful,[(319,430)],(326,416,45,25),hand)
    tcp=from_wxyz(read(successful/'device_readback.json')['robot_after']['tcp_pose_m_wxyz'])
    older_contact=key+delta*.001
    tool_point=(older_contact-tcp[:3,3])@tcp[:3,:3]
    if not (.017<tool_point[0]<.034 and abs(tool_point[1])<.007 and .039<tool_point[2]<.062):
        raise RuntimeError('Inferred contact feature is outside prior measured tool geometry')
    return tool_point


def plan(arm):
    robot=arm.robot
    start,q0=ordinary_start(arm,capture)
    limits=read(LIMITS)
    h=np.array(read(HAND_EYE)['T_camera_to_gripper'])
    refs=read(station/'plan.json')['geometry']
    axis=np.array(refs['guide_forward_world'])
    across=np.cross(UP,axis)
    R=np.column_stack((across,UP,axis))
    # Match the same rigid airframe features across the two preparation views.
    old_pixels=np.array([(289.,321.),(375.,320.),(179.,317.),(455.,311.),(318.,366.),(332.,365.)],
                        np.float32).reshape(-1,1,2)
    old_image=cv2.imread(str(first_start/'rgb/002.png'),0)
    current_image=cv2.imread(str(capture/'rgb/002.png'),0)
    options=dict(winSize=(25,25),maxLevel=3)
    matched,success,_=cv2.calcOpticalFlowPyrLK(old_image,current_image,old_pixels,None,**options)
    backwards,reverse,_=cv2.calcOpticalFlowPyrLK(current_image,old_image,matched,None,**options)
    if not (np.all(success) and np.all(reverse) and
            np.max(np.linalg.norm(old_pixels[:,0]-backwards[:,0],axis=1))<1.0):
        raise RuntimeError('Current battery rear and airframe could not be registered together')
    flow=matched[:,0]
    old=infer(first_start,[tuple(map(int,p)) for p in old_pixels[:4,0]],h,
              power=[tuple(map(float,p)) for p in old_pixels[4:,0]],tail_roi=(308,351,61,27))
    survey=infer(capture,[tuple(np.rint(p).astype(int)) for p in flow[:4]],h,
                 power=[tuple(map(float,p)) for p in flow[4:]],tail_roi=(303,373,74,29))
    datum=np.median([s['rear'] for s in old],axis=0)
    current_rear=np.median([s['rear'] for s in survey],axis=0)
    old_tail=np.median([s['tail_world'] for s in old],axis=0)
    live_tail=np.median([s['tail_world'] for s in survey],axis=0)
    tail_shift=np.median(live_tail-old_tail,axis=0)
    body_shift=current_rear-datum
    relative_seat_shift=float((tail_shift-body_shift)@axis)
    if np.linalg.norm(body_shift)>.0035 or abs(relative_seat_shift)>.003:
        raise RuntimeError(f'Airframe or battery seating changed: body shift {body_shift*1000.}, relative seating {relative_seat_shift*1000.:.2f} mm')
    # Forward estimates agree across the battery and fixed shell. Vertical transfer
    # uses the body alone to avoid interpreting battery seating variation as a height shift.
    registered_shift=body_shift+(.5*relative_seat_shift)*axis

    left_polygon=[(530,432),(533,423),(538,416),(548,415),(548,429),(543,433)]
    right_polygon=[(744,524),(751,525),(760,533),(760,540),(753,541),(745,536)]
    left=contact_cloud(bilateral/'left/hd',left_polygon,h)
    right=contact_cloud(bilateral/'right/halt_hd',right_polygon,h)
    left=[points+registered_shift*1000. for points in left]
    right=[points+registered_shift*1000. for points in right]
    axial_mm,height_mm,overlap_mm=common_contact(left,right,axis)
    contact_tool=tool_calibration(h)
    transverse_centers=np.array([np.median(np.concatenate(side)@across) for side in (left,right)])*.001
    lateral_goal=float(np.mean(transverse_centers))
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
    for end in (goal,pull):
        require_horizontal_guide_alignment(end,guide,limits)
    extent=float((goal[:3]-start[:3])@axis)
    if not .038<extent<.069 or abs(goal[2]-start[2])>.007:
        raise RuntimeError(f'Forward grasp estimate is outside the checked fixture range ({extent*1000.:.1f} mm)')

    sources=(capture,preparation,bilateral/'left/hd',bilateral/'right/halt_hd')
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

    return dict(start_tcp=start.tolist(),start_q=q0.tolist(),capture=str(capture),guide=guide,route=route,
                latch_source=str(bilateral),left_polygon_uv=left_polygon,right_polygon_uv=right_polygon,
                relative_seating_shift_mm=relative_seat_shift*1000.,
                registered_bilateral_shift_world_mm=(registered_shift*1000.).tolist(),
                current_rear_landmarks_uv=flow[:4].tolist(),contact_xyz_m=p_contact.tolist(),
                pad_contact_axial_mm=axial_mm,pad_contact_height_mm=height_mm,pad_joint_overlap_radius_mm=overlap_mm,
                tip_contact_from_tcp_mm=(contact_tool*1000.).tolist(),
                approach_axial_mm=extent*1000.,grasp_target_raw=154,travel_after_closing_mm=50.)


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    report=plan(arm)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
