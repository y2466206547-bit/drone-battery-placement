"""Place the nose-down held battery on the measured acrylic plane."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import signal
import time

import cv2
import numpy as np
from flexivrdk import Model,Mode
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_deposit_board_geometry_20261208 import clipped_cloud,records
from air3s_exposed_battery_side_photo_20261208 import margins_at
from air3s_held_board_vertical_checked_20261208 import BODY_LO,BODY_HI
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,HAND_EYE,LIMITS,RESOURCE,read
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_reset80_after_exit_clearance_20261208 import held
from air3s_regrasp_right_oblique_20261208 import PROFILE,SERIAL,sample_path,verify_camera
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from policy.deployment.hand_eye import from_wxyz,inverse
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,Robotiq,ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

OUT=Path('/tmp/air3s-place-upright-on-acrylic-20261208')
GRIP=ARCHIVE/'20261208T090137.767176Z'/'successful_rear_grip_reference.json'
UP=np.array([0.,0.,1.])
BOARD_EDGE_MARGIN_MM=31.
POSITION_TOLERANCE_M=.00065
MAX_PLACEMENT_XY_TOLERANCE_M=.003


class BoardContact(Exception):
    pass


def stop_signal(number,_frame):
    raise InterruptedError(f'Stop signal {number}')


def placement_xy_tolerance(edge_margin_mm, path_margins_mm, *, opening=False):
    arm, _, tool, battery = path_margins_mm
    spare_mm = min(edge_margin_mm - BOARD_EDGE_MARGIN_MM, arm - 23., tool - 5.)
    if not opening:
        spare_mm = min(spare_mm, battery - 7.)
    return min(MAX_PLACEMENT_XY_TOLERANCE_M, max(0., spare_mm) * .001)


def within_placement(actual, goal, xy_tolerance, angle_tolerance):
    delta = np.asarray(actual) - goal
    return (np.linalg.norm(delta[:2]) <= xy_tolerance
            and within(np.r_[goal[:2], actual[2:]], goal, POSITION_TOLERANCE_M, angle_tolerance))


def plan(arm,folder,position=None,yaw=0.,alternate_q=None,resume_hover=False,supported_run=None):
    r=arm.robot
    reference=folder/'continuation_reference.json'
    ref=read(supported_run/'support.json') if supported_run else read(reference if resume_hover and reference.exists() else folder/'result.json')
    marker=read(folder/'board_target.json')
    tcp=robot_sample(r,Mode.IDLE)['tcp_pose_m_wxyz']
    q0=np.asarray(r.states().q)
    if not r.stopped() or r.busy() or not within(tcp,ref['tcp'],.0007,.007):
        raise RuntimeError('Upright grip pose is no longer current')
    tool=from_wxyz(tcp)
    T_tool_body=inverse(np.asarray(read(GRIP)['T_battery_tcp_confirmed']))
    B=tool@T_tool_body
    if B[:3,2]@(-UP)<np.cos(np.deg2rad(3.)):
        raise RuntimeError('Battery is not upright in the current wrist pose')
    target=np.asarray(marker['target_board_xyz_mm'])*.001
    if position is not None:
        target[:2]=np.asarray(position)*.001
    outline=cv2.convexHull(np.ascontiguousarray(np.asarray(marker['corners_world_mm'],dtype=np.float32)[:,:2]))[:,0]
    edge=float(cv2.pointPolygonTest(outline,tuple(target[:2]*1000.),True))
    if edge<BOARD_EDGE_MARGIN_MM:
        raise RuntimeError('Selected placement cannot fit within the marked board')
    tip_local=(T_tool_body@np.array([0.,0.,.11835,1.]))[:3]
    n=np.asarray(marker['normal'])
    final_tool=tool.copy()
    final_tool[:3,:3]=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@tool[:3,:3]
    # Use the lowest part of the flat end for initial contact prediction.
    end_corners=np.array([[a,b,.11835,1.] for a in (-.0205,.0205) for b in (-.0175,.0175)])
    foot=final_tool[:3,:3]@tip_local
    corners=(end_corners@(final_tool@T_tool_body).T)[:,:3]-tool[:3,3]
    lowest=float(min(corners@n))
    predicted_height=(target@n - np.dot(target[:2]-foot[:2],n[:2])-lowest)/n[2]
    destination=tcp.copy()
    destination[:2]=target[:2]-foot[:2]
    destination[2]=predicted_height
    destination[3:]=Rotation.from_matrix(final_tool[:3,:3]).as_quat(scalar_first=True)
    high=destination.copy()
    high[2]=tcp[2]
    hover=destination.copy()
    hover[2]+=.023
    if resume_hover:
        hover[2]=tcp[2]
    touch_limit=destination.copy()
    touch_limit[2]-=marker['requires_contact_within_mm']*.001
    if not .04<destination[2]<.16 or np.linalg.norm(high[:2]-tcp[:2])>.26:
        raise RuntimeError('Selected board does not give a usable deposit pose')

    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    camera=read(folder/'manifest.json')['devices']['camera']['rgb']['profile']
    rect=(0,0,camera['width']-1,camera['height']-1)
    accum=[]
    for row in records(folder):
        world,_,_,_=clipped_cloud(folder,row,hand,rect)
        P=world[::7]*.001
        local=(P-tool[:3,3])@tool[:3,:3]
        body=(P-B[:3,3])@B[:3,:3]
        own=np.all((body>=BODY_LO-.009)&(body<=BODY_HI+.009),axis=1)
        for lo,hi in np.r_[OPEN,CLOSED]:
            own|=np.all((local>=lo-.011)&(local<=hi+.011),axis=1)
        accum.append(P[~own])
    points=np.vstack(accum)
    near=points[(points[:,2]<.57)&(points[:,2]>-.13)]
    floor=(near-target)@n<.005
    if resume_hover:
        below_local_edge_noise=np.where(((near-target)@n<.0095)&~floor)[0]
        for index in below_local_edge_noise:
            if cv2.pointPolygonTest(outline,tuple(near[index,:2]*1000.),False)>=0:
                floor[index]=True
    geom,links=load_geometry(RESOURCE)
    off=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias=tool@inverse(forward(q0,geom)[-1]@off)
    local=(near-bias[:3,3])@bias[:3,:3]
    pedestal=(np.linalg.norm(local[:,:2],axis=1)<.08)&(local[:,2]>-.005)&(local[:,2]<.15)
    everything=cKDTree(near[~pedestal])
    elevated=cKDTree(near[~floor&~pedestal])
    hardware=np.r_[OPEN[:3],CLOSED]
    model=Model(r)
    qlim=np.array(r.info().q_min),np.array(r.info().q_max)

    def check(a,b,q,opening=False,near_board=False):
        q=np.asarray(q)
        minima=np.full(4,np.inf)
        for i,s in enumerate(sample_path(np.asarray(a),np.asarray(b))):
            if i:
                ok,new=model.reachable(s.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(new)-q))>np.deg2rad(4.):
                    return None,['ik',i]
                q=np.asarray(new)
            X=from_wxyz(s)
            local_body=X@T_tool_body
            sigma,cond=jacobian_metrics(q,geom)
            pieces=OPEN if opening else hardware
            _,arm_gap,joint=margins_at(q,geom,links,off,bias,pieces,everything,qlim)
            tool_gap=min(point_distance(everything,X,*piece,ceiling=.045)*1000. for piece in pieces)
            body_gap=point_distance(elevated if near_board else everything,
                                    local_body,BODY_LO,BODY_HI,ceiling=.045)*1000.
            if arm_gap<23. or joint<5. or sigma<.082 or cond>13.8 or tool_gap<5. or (not opening and body_gap<7.):
                return None,['margin',i,[arm_gap,joint,tool_gap,body_gap,sigma,cond],s.tolist()]
            minima=np.minimum(minima,[arm_gap,joint,tool_gap,body_gap])
        return dict(goal=np.asarray(b).tolist(),q=q.tolist(),min_margins_mm=minima.tolist()),None

    if supported_run:
        retreat=tcp.copy()
        retreat[2]+=.025
        leg,reason=check(tcp,retreat,q0,opening=True,near_board=True)
        return dict(start=tcp.tolist(),reference=str(supported_run/'supported/rgb/002.png'),limits=read(LIMITS),
                    board_edge_margin_mm=edge,found=leg is not None,checked=[leg],rejections=[reason]),check

    joint_path=[]
    transition=None
    if alternate_q is not None:
        previous=q0
        minimum=np.full(6,np.inf)
        for u in np.linspace(0.,1.,23)[1:]:
            step=tcp+(high-tcp)*u
            seed=q0+(np.array(alternate_q)-q0)*u
            ok,solution=model.reachable(step.tolist(),seed.tolist(),False)
            if not ok or max(abs(np.array(solution)-previous))>np.deg2rad(4.5):
                transition=['continuity',float(u)]
                break
            this=np.asarray(solution)
            for sample in np.linspace(previous,this,7):
                X=bias@forward(sample,geom)[-1]@off
                g=Rotation.from_matrix(X[:3,:3]).as_quat(scalar_first=True)
                b1=point_distance(everything,X@T_tool_body,BODY_LO,BODY_HI,ceiling=.045)*1000.
                t1=min(point_distance(everything,X,*piece,ceiling=.045)*1000. for piece in hardware)
                _,arm1,j1=margins_at(sample,geom,links,off,bias,hardware,everything,qlim)
                v,k=jacobian_metrics(sample,geom)
                minimum=np.minimum(minimum,[arm1,j1,t1,b1,v,1./k])
                if (arm1<32. or j1<5. or t1<9. or b1<12. or v<.082 or k>13.8
                        or not within(np.r_[X[:3,3],g],step,.0045,.022)):
                    transition=['configuration route',float(u),minimum.tolist()]
                    break
            if transition:
                break
            joint_path.append(dict(q=this.tolist(),tcp=step.tolist()))
            previous=this
        a=dict(goal=high.tolist(),q=previous.tolist(),min_margins_mm=minimum[:4].tolist()) if not transition else None
        why=transition
    else:
        a,why=check(tcp,high,q0)
    b,bwhy=check(high,hover,a['q']) if a else (None,why)
    contact,cwhy=check(hover,touch_limit,b['q'],near_board=True) if b else (None,bwhy)
    safe_release,rwhy=check(touch_limit,hover,contact['q'],opening=True,near_board=True) if contact else (None,cwhy)
    output=dict(start=tcp.tolist(),target_surface_world_mm=marker['target_board_xyz_mm'],
                selected_board_world_mm=(target*1000.).tolist(),yaw_adjustment_deg=yaw,board_edge_margin_mm=edge,
                predicted_support_tcp_z_mm=predicted_height*1000.,hover=hover.tolist(),
                touch_limit=touch_limit.tolist(),limits=read(LIMITS),
                checked=[a,b,contact,safe_release],rejections=[why,bwhy,cwhy,rwhy],
                reference=str(folder/'rgb/002.png'),contact_window_mm=marker['requires_contact_within_mm'],
                board_normal=n.tolist(),
                checked_joint_transition=joint_path,
                found=all(z is not None for z in (a,b,contact,safe_release)))
    return output, check


def execute(arm,folder,info,check,out,incremental=False,direct_final=False):
    r=arm.robot
    spec=spec_from_file_location('runner',ARCHIVE/'20261203T105700.291854Z/take_side_photo.py')
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=held
    runner.GATE_POSITION=.00028 if incremental else POSITION_TOLERANCE_M
    runner.GATE_ANGLE=.008
    limits=info['limits']
    cfg=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.04,max_linear_m_s2=.016,
                max_force_change_n=limits['force_change_stop_n'],
                contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                           [limits['absolute_axis_torque_stop_nm']]*3)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as log_file:
        def log(name,**data):
            log_file.write(json.dumps(dict(event=name,t_ns=time.monotonic_ns(),**data))+'\n')
            if name!='feedback':
                print(name,data,flush=True)

        with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
            if camera.metadata['serial']!=SERIAL:
                raise RuntimeError('Unexpected camera serial')
            verify_camera(Path(info['reference']),camera,out)
            baseline=runner.baseline(r,Mode.IDLE,np.asarray(info['start']),port)
            thresholds=[limits[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                           'absolute_axis_torque_stop_nm','torque_change_stop_nm')]

            def guard(device,mode):
                state=robot_sample(device,mode)
                w=state['wrench']
                diff=w-baseline
                values=[max(abs(w[:3])),np.linalg.norm(diff[:3]),max(abs(w[3:])),np.linalg.norm(diff[3:])]
                if any(x>=y for x,y in zip(values,thresholds)):
                    raise RuntimeError('Force or torque exceeded the configured limit')
                return state

            edge_margin=info['board_edge_margin_mm']

            def move(goal,name,speed,*,near_board=False,opening=False):
                s=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
                test,why=check(s,goal,np.asarray(r.states().q),near_board=near_board,opening=opening)
                if not test:
                    raise RuntimeError(f'Current route failed {name}: {why}')
                runner.LINEAR_SPEED=speed
                with motion_mode(r,Mode,True,cfg,log) as mode:
                    r.SetNullSpacePosture(list(r.states().q))
                    r.SetNullSpaceObjectives(0.,0.,1.)
                    if name!='settled_board_probe':
                        xy_tolerance=placement_xy_tolerance(edge_margin,test['min_margins_mm'],opening=opening)
                        original_sample=runner.robot_sample
                        if not incremental and xy_tolerance>POSITION_TOLERANCE_M:
                            def within_segment(actual,target,position_tolerance,angle_tolerance):
                                if target is goal:
                                    return within_placement(actual,goal,xy_tolerance,angle_tolerance)
                                return within(actual,target,position_tolerance,angle_tolerance)

                            runner.within=within_segment
                            log('placement_xy_tolerance',segment=name,xy_tolerance_mm=xy_tolerance*1000.)
                            if near_board and np.linalg.norm(s[:2]-goal[:2])<.0001:
                                def sample_in_corridor(device,mode):
                                    state=original_sample(device,mode)
                                    if np.linalg.norm(state['tcp_pose_m_wxyz'][:2]-goal[:2])>xy_tolerance:
                                        raise RuntimeError('The vertical move left the measured clear area')
                                    return state

                                runner.robot_sample=sample_in_corridor
                        try:
                            runner.execute(r,s,goal,name,baseline,cfg,port,log)
                        finally:
                            runner.within=within
                            runner.robot_sample=original_sample
                        return
                    r.SendCartesianMotionForce(goal.tolist(),[0.]*6,speed,cfg.max_angular_rad_s,
                                               cfg.max_linear_m_s2,cfg.max_angular_rad_s2)
                    deadline=time.monotonic()+4.5
                    stable=None
                    next_jaw=0.
                    while time.monotonic()<deadline:
                        now=time.monotonic()
                        state=contact_guard(r,mode)
                        measured=state['tcp_pose_m_wxyz']
                        if (np.linalg.norm((measured-goal)[:2])>.0015 or measured[2]<goal[2]-.0007
                                or not within(np.r_[goal[:3],measured[3:]],goal,.001,.008)):
                            raise RuntimeError('Small descent left its reviewed Cartesian corridor')
                        if now>=next_jaw:
                            held(port)
                            next_jaw=now+.16
                        log('feedback',segment=name,tcp=measured.tolist(),goal=goal.tolist(),
                            wrench_world=state['wrench'].tolist())
                        near_z=abs(measured[2]-goal[2])<.00035 and s[2]-measured[2]>.00025
                        slow=abs(state['tcp_vel'][2])<.00012
                        stable=(stable or now) if near_z and slow else None
                        if stable and now-stable>.14:
                            return
                        time.sleep(.025)
                    if abs(guard(r,mode)['tcp_vel'][2])>.00025:
                        raise TimeoutError('Small descent did not settle')

            def change_elbow(waypoints):
                mode=Mode.NRT_JOINT_POSITION
                start_pose=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
                try:
                    r.SwitchMode(mode)
                    for i,row in enumerate(waypoints):
                        goal=np.array(row['q'])
                        start_q=np.array(r.states().q)
                        delta=goal-start_q
                        if max(abs(delta))>np.deg2rad(4.8):
                            raise RuntimeError('Actual elbow pose differs from the checked route')
                        speed=np.maximum(abs(delta)/1.3,.0012)
                        log('elbow_waypoint_start',index=i,q=goal.tolist())
                        r.SendJointPosition(goal.tolist(),[0.]*7,[0.]*7,speed.tolist(),[.065]*7)
                        deadline=time.monotonic()+5.
                        jaw_next=0.
                        while time.monotonic()<deadline:
                            s=guard(r,mode)
                            state=r.states()
                            q=np.array(state.q)
                            fraction=np.clip((q-start_q)@delta/max(float(delta@delta),1.e-12),0.,1.)
                            route_error=max(abs(q-start_q-fraction*delta))
                            if route_error>np.deg2rad(.5) or not within(s['tcp_pose_m_wxyz'],row['tcp'],.006,.030):
                                raise RuntimeError('Elbow motion left the reviewed position or orientation corridor')
                            if time.monotonic()>=jaw_next:
                                held(port)
                                jaw_next=time.monotonic()+.16
                            log('feedback',segment='elbow_transition',index=i,tcp=s['tcp_pose_m_wxyz'].tolist(),
                                q=q.tolist(),wrench_world=s['wrench'].tolist())
                            if max(abs(goal-q))<np.deg2rad(.19) and max(abs(np.asarray(state.dq)))<np.deg2rad(.30):
                                break
                            time.sleep(.025)
                        else:
                            raise TimeoutError('Elbow motion did not settle')
                finally:
                    r.Stop()
                    deadline=time.monotonic()+2.
                    while not (r.stopped() and r.mode()==Mode.IDLE) and time.monotonic()<deadline:
                        time.sleep(.02)
                    if not r.stopped() or r.mode()!=Mode.IDLE:
                        raise RuntimeError('Elbow stop could not be confirmed')
                    log('elbow_stopped',tcp=guard(r,Mode.IDLE)['tcp_pose_m_wxyz'].tolist(),
                        delta_from_initial_mm=float(np.linalg.norm(np.array(r.states().tcp_pose)[:3]-start_pose[:3])*1000.))

            runner.robot_sample=guard
            if info['checked_joint_transition']:
                change_elbow(info['checked_joint_transition'])
            if not direct_final:
                for name,leg,speed in zip(('over_board','lower_to_hover'),info['checked'][:2],(.010,.006)):
                    move(np.asarray(leg['goal']),name,speed)
            near=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
            descent_goal=np.asarray(info['touch_limit']).copy()
            xy_shift=near[:2]-descent_goal[:2]
            edge_margin-=np.linalg.norm(xy_shift)*1000.
            if edge_margin<BOARD_EDGE_MARGIN_MM:
                raise RuntimeError('Actual landing footprint exceeds the available board area')
            n=np.asarray(info['board_normal'])
            height_shift=-float(xy_shift@n[:2])/n[2]
            descent_goal[:2]=near[:2]
            descent_goal[2]+=height_shift
            predicted_contact_mm=info['predicted_support_tcp_z_mm']+height_shift*1000.
            baseline=runner.baseline(r,Mode.IDLE,near,port)
            log('before_board_descent',tcp=near.tolist(),board_world_mm=info['selected_board_world_mm'],
                predicted_contact_mm=predicted_contact_mm,gravity_baseline=baseline.tolist(),jaw=held(port))
            support_seen=False
            onset=None
            samples=[]
            moving_reference=[]
            def contact_guard(device,mode):
                nonlocal support_seen,onset
                state=guard(device,mode)
                if mode==Mode.IDLE:
                    return state
                rise=float(state['wrench'][2]-baseline[2])
                samples.append(rise)
                z=state['tcp_pose_m_wxyz'][2]*1000.
                height_error=z-predicted_contact_mm
                if not incremental:
                    speed=float(state['tcp_vel'][2])
                    if 8.<height_error<16. and speed<-.0005:
                        moving_reference.append(rise)
                    relative=rise-float(np.median(moving_reference)) if moving_reference else rise
                    if height_error>8. and (rise>=4.5 or speed>.0007):
                        raise RuntimeError('Unexpected load or motion above the acrylic support window')
                    if -info['contact_window_mm']-1.<=height_error<=8. and rise>=1.20 and (relative>=1.15 or speed>-.00032):
                        onset=onset or time.monotonic()
                        if time.monotonic()-onset>=.16:
                            support_seen=True
                            log('board_support_detected',tcp=state['tcp_pose_m_wxyz'].tolist(),vertical_force_change_n=rise,
                                relative_to_descent_force_n=relative)
                            raise BoardContact()
                    else:
                        onset=None
                    return state
                if rise>=3.5:
                    onset=onset or time.monotonic()
                    if time.monotonic()-onset>=.10:
                        if abs(z-predicted_contact_mm)>info['contact_window_mm']+1.:
                            raise RuntimeError(f'Unexpected contact before measured board height at {z:.2f} mm')
                        support_seen=True
                        log('board_support_detected',tcp=state['tcp_pose_m_wxyz'].tolist(),vertical_force_change_n=rise)
                        raise BoardContact()
                else:
                    onset=None
                return state
            runner.robot_sample=contact_guard
            try:
                if incremental:
                    floor=float(descent_goal[2])
                    fixed_xy=near[:2].copy()
                    while not support_seen:
                        current=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
                        current_z=float(current[2])
                        if current_z-floor<.0002:
                            break
                        goal=current.copy()
                        goal[:2]=fixed_xy
                        expected_gap=current_z-.001*predicted_contact_mm
                        goal[2]=max(floor,current_z-(.002 if expected_gap>.010 else .0008))
                        move(goal,'settled_board_probe',.0014,near_board=True)
                        # Compare stationary samples, avoiding direction-dependent
                        # wrench changes while a low-speed descent is active.
                        rests=[]
                        for _ in range(8):
                            time.sleep(.045)
                            rests.append(float(guard(r,Mode.IDLE)['wrench'][2]-baseline[2]))
                        rise=float(np.median(rests))
                        tcp_now=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
                        log('settled_probe_sample',tcp=tcp_now.tolist(),vertical_force_change_n=rise)
                        if current_z-tcp_now[2]<.00018 and rise<1.10:
                            raise RuntimeError('Board probe did not make the expected progress')
                        if rise>=1.10:
                            if abs(tcp_now[2]*1000.-predicted_contact_mm)>info['contact_window_mm']+1.:
                                raise RuntimeError('Stationary contact lies outside the board height window')
                            support_seen=True
                            log('board_support_detected',tcp=tcp_now.tolist(),vertical_force_change_n=rise)
                else:
                    move(descent_goal,'down_to_board',.0014,near_board=True)
            except BoardContact:
                pass
            runner.robot_sample=guard
            final=guard(r,Mode.IDLE)
            stationary=[]
            for _ in range(6):
                held(port)
                stationary.append(guard(r,Mode.IDLE)['wrench'][2]-baseline[2])
                time.sleep(.045)
            support=float(np.median(stationary))
            evidence=dict(support_detected=support_seen,support_change_n=support,tcp=final['tcp_pose_m_wxyz'].tolist(),
                          peak_upward_force_change_n=max(samples,default=0.))
            (out/'support.json').write_text(json.dumps(evidence,indent=2)+'\n')
            if not support_seen or support<.48:
                raise RuntimeError(f'Board support could not be verified while holding (upward load {support:.2f} N)')
            actual=final['tcp_pose_m_wxyz']
            edge_margin-=np.linalg.norm(actual[:2]-near[:2])*1000.
            if edge_margin<BOARD_EDGE_MARGIN_MM:
                raise RuntimeError('Actual support position is too near the board edge')
            retreat=actual.copy()
            retreat[2]+=.025
            release_route,reason=check(actual,retreat,np.asarray(r.states().q),opening=True,near_board=True)
            if release_route is None:
                raise RuntimeError(f'Open withdrawal route changed: {reason}')
            jaw=Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',
                        gripper_speed=0,gripper_force=0,open_position=0,close_position=108))
            held(port,reconnect_idle=True)
            for raw in (82,0):
                guard(r,Mode.IDLE)
                jaw.command('open',raw,deadline_ns=time.monotonic_ns()+500_000_000)
                end=time.monotonic()+3.5
                while time.monotonic()<end:
                    guard(r,Mode.IDLE)
                    state=jaw.read()
                    if not ready_gripper(state) or state['gOBJ']==1:
                        raise RuntimeError('Obstruction or fault while releasing the supported battery')
                    if state['requested_position_raw']==raw and state['gOBJ']==3 and abs(state['position_raw']-raw)<=4:
                        break
                    time.sleep(.03)
                else:
                    raise TimeoutError('Opening did not settle')
                log('supported_release',requested_raw=raw,jaw=state)
            runner.guard_jaws=lambda fd,reconnect_idle=False:open_status(fd,startup=reconnect_idle)
            base=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
            baseline=runner.baseline(r,Mode.IDLE,base,port)
            up=base.copy()
            up[2]+=.025
            move(up,'retreat_up_after_release',.004,near_board=True,opening=True)
            end=guard(r,Mode.IDLE)
            result=dict(stopped=r.stopped(),mode=r.mode().name,tcp=end['tcp_pose_m_wxyz'].tolist(),
                        jaw=open_status(port,startup=True),support=evidence,release_completed=True,
                        after_release_up_mm=float((end['tcp_pose_m_wxyz'][2]-base[2])*1000.))
            (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            view=out/'placed'
            view.mkdir()
            save_snapshot(camera,view,robot=arm,timeout_s=12)
            log('placed_and_withdrawn',**result)


def complete_supported_release(arm,info,check,supported_run,out):
    r=arm.robot
    evidence=read(supported_run/'support.json')
    if not evidence['support_detected'] or evidence['support_change_n']<.48:
        raise RuntimeError('The board must already support the battery')
    prior=next(e for e in map(json.loads,(supported_run/'motion_events.jsonl').read_text().splitlines())
               if e['event']=='before_board_descent')
    baseline=np.asarray(prior['gravity_baseline'])
    spec=spec_from_file_location('runner',ARCHIVE/'20261203T105700.291854Z/take_side_photo.py')
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    limits=info['limits']
    cfg=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.04,max_linear_m_s2=.016,
                max_force_change_n=limits['force_change_stop_n'],
                contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+[limits['absolute_axis_torque_stop_nm']]*3)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as log_file, serial_port('/dev/ttyUSB0') as fd, \
            closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as cam:
        if cam.metadata['serial']!=SERIAL:
            raise RuntimeError('Unexpected camera serial')

        def log(event,**fields):
            log_file.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**fields))+'\n')
            if event!='feedback':
                print(event,fields,flush=True)

        def guard(device,mode):
            state=robot_sample(device,mode)
            w=state['wrench']
            difference=w-baseline
            if (max(abs(w[:3]))>=limits['absolute_axis_force_stop_n'] or max(abs(w[3:]))>=limits['absolute_axis_torque_stop_nm']
                    or np.linalg.norm(difference[:3])>=limits['force_change_stop_n']
                    or np.linalg.norm(difference[3:])>=limits['torque_change_stop_nm']):
                raise RuntimeError('Force or torque exceeded the configured limit')
            return state

        verify_camera(Path(info['reference']),cam,out)
        jaw=Robotiq(fd,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',gripper_speed=0,
                    gripper_force=0,open_position=0,close_position=108))
        held(fd,reconnect_idle=True)
        start=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
        if not within(start,evidence['tcp'],.00045,.007):
            raise RuntimeError('Robot no longer matches the board support pose')
        still=[]
        for _ in range(10):
            still.append(float(guard(r,Mode.IDLE)['wrench'][2]-baseline[2]))
            held(fd)
            time.sleep(.035)
        measured=float(np.median(still))
        if measured<.65:
            raise RuntimeError(f'Board support no longer reads as loaded ({measured:.2f} N)')
        log('support_before_release',delta_fz_n=measured,tcp=start.tolist())
        for raw in (82,0):
            guard(r,Mode.IDLE)
            jaw.command('open',raw,deadline_ns=time.monotonic_ns()+500_000_000)
            end=time.monotonic()+4.
            while time.monotonic()<end:
                guard(r,Mode.IDLE)
                state=jaw.read()
                if not ready_gripper(state) or state['gOBJ']==1:
                    raise RuntimeError('Obstruction or fault while opening the supported gripper')
                if state['requested_position_raw']==raw and state['gOBJ']==3 and abs(state['position_raw']-raw)<=4:
                    break
                time.sleep(.026)
            else:
                raise TimeoutError('Opening did not settle')
            log('supported_release',requested_raw=raw,jaw=state)

        goal=np.asarray(info['checked'][0]['goal'])
        end_pose=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
        test,why=check(end_pose,goal,np.asarray(r.states().q),opening=True,near_board=True)
        if not test:
            raise RuntimeError(f'Open withdrawal route changed: {why}')
        runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
        runner.robot_sample=guard
        runner.GATE_POSITION=.0008
        runner.GATE_ANGLE=.008
        runner.LINEAR_SPEED=.004
        baseline=runner.baseline(r,Mode.IDLE,end_pose,fd)
        with motion_mode(r,Mode,True,cfg,log) as mode:
            r.SetNullSpacePosture(list(r.states().q))
            r.SetNullSpaceObjectives(0.,0.,1.)
            runner.execute(r,end_pose,goal,'retreat_up_after_release',baseline,cfg,fd,log)
        end=guard(r,Mode.IDLE)
        result=dict(stopped=r.stopped(),mode=r.mode().name,tcp=end['tcp_pose_m_wxyz'].tolist(),
                    jaw=open_status(fd,startup=True),support=evidence,release_completed=True,
                    after_release_up_mm=float((end['tcp_pose_m_wxyz'][2]-end_pose[2])*1000.))
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        view=out/'placed'
        view.mkdir()
        save_snapshot(cam,view,robot=arm,timeout_s=12)
        log('placed_and_withdrawn',**result)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop_signal)
    signal.signal(signal.SIGHUP,stop_signal)
    p=argparse.ArgumentParser()
    p.add_argument('capture',type=Path)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--xy',type=float,nargs=2)
    p.add_argument('--yaw',type=float,default=0.)
    p.add_argument('--candidates',type=Path)
    p.add_argument('--alternate',type=Path)
    p.add_argument('--incremental',action='store_true')
    p.add_argument('--direct-final',action='store_true')
    p.add_argument('--continuation-log',type=Path)
    p.add_argument('--supported-run',type=Path)
    a=p.parse_args()
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    if a.continuation_log:
        last=next(row for row in reversed([json.loads(s) for s in a.continuation_log.read_text().splitlines()])
                  if row['event']=='stop_confirmed')
        tcp=last['after_tcp_m_wxyz']
        (a.capture/'continuation_reference.json').write_text(json.dumps(dict(tcp=tcp))+'\n')
        body=from_wxyz(tcp)@inverse(np.asarray(read(GRIP)['T_battery_tcp_confirmed']))
        a.xy=((body@np.array([0.,0.,.11835,1.]))[:2]*1000.).tolist()
    if a.supported_run:
        result,check=plan(arm,a.capture,resume_hover=True,supported_run=a.supported_run)
    elif a.alternate:
        result=None
        for item in sorted(read(a.alternate),key=lambda i:i['quality'][0],reverse=True):
            if item['quality'][0]<.082 or item['quality'][2]<5. or item['path'][-1][0][2]<.229:
                continue
            trial,check=plan(arm,a.capture,item['target'],0.,item['path'][-1][1]);result=trial
            print('ALTERNATE',item['target'],result['found'],next((i for i in result['rejections'] if i),None),flush=True)
            if result['found']:
                break
        if result is None:
            raise RuntimeError('No valid alternate configuration for the current board')
    elif a.candidates:
        for item in read(a.candidates):
            if item[0]<.083:
                continue
            try:
                result,check=plan(arm,a.capture,item[3:5],item[5])
            except RuntimeError as exc:
                print('CANDIDATE',item[3:6],str(exc),flush=True)
                continue
            print('CANDIDATE',item[3:6],result['found'],next((i for i in result['rejections'] if i),None),flush=True)
            if result['found']:
                break
    else:
        result,check=plan(arm,a.capture,a.xy,a.yaw,resume_hover=a.incremental or a.direct_final)
    (out/'plan.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PLACEMENT',result,flush=True)
    if a.execute and result['found']:
        if a.supported_run:
            complete_supported_release(arm,result,check,a.supported_run,out)
        else:
            execute(arm,a.capture,result,check,out,a.incremental,a.direct_final)
