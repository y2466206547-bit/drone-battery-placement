"""Photograph both installed Air 3S latch faces from the repositioned fixture."""
import argparse
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import itertools
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode, Model
import numpy as np
from scipy.linalg import null_space
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import (
    ARCHIVE, HAND_EYE, LIMITS, RESOURCE, UP, agreement, infer, ordinary_start, read)
from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from air3s_prepare_for_guided_insertion_plan import observe, reserve, tool_parts
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.live_approach import motion_mode, robot_sample
from policy.deployment.pick_place import TaskConfig, differences, within
from teaching.camera_snapshot import PROFILE, check_camera, save_snapshot
from teaching.devices import Flexiv, Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

CAPTURE = Path('/tmp/air3s-live-scene-20261204/20261208T033434.220138Z')
START_ALIGN = ARCHIVE/'20261208T033233.442542Z'
PLAN = Path('/tmp/air3s_bilateral_latch_photo_20261208.json')
OUT = Path('/tmp/air3s-bilateral-latches-20261208')
HD = (1280,800,10)


def pose(tf):
    return np.r_[tf[:3,3], Rotation.from_matrix(tf[:3,:3]).as_quat()[[3,0,1,2]]]


def samples(first,last):
    dist,angle=differences(first,last)
    n=max(3,int(np.ceil(max(dist/.008,angle/np.deg2rad(3.5))))+1)
    t=np.linspace(0.,1.,n)
    orientations=Rotation.from_quat(np.array([first,last])[:,[4,5,6,3]])
    return np.c_[first[:3]+t[:,None]*(last[:3]-first[:3]),
                 Slerp([0.,1.],orientations)(t).as_quat()[:,[3,0,1,2]]]


def planner(arm):
    robot=arm.robot
    start,q_start=ordinary_start(arm,CAPTURE)
    reference=read(START_ALIGN/'result.json')
    if not within(start,np.asarray(reference['tcp']),.0012,.014):
        raise RuntimeError('Rear staging view changed after final open alignment')
    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    rear_data=infer(CAPTURE,[(289,322),(375,320),(180,317),(455,311)],hand,
                    power=[(318,365),(332,365)],tail_roi=(308,351,61,27))
    tail=np.median([item['tail_world'][1] for item in rear_data],axis=0)
    f=np.asarray(read(START_ALIGN/'plan.json')['geometry']['guide_forward_world'])
    across=np.cross(UP,f)
    geometry,links=load_geometry(RESOURCE)
    tool_offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    model_basis=from_wxyz(start)@inverse(forward(q_start,geometry)[-1]@tool_offset)
    if np.linalg.norm(model_basis[:3,3])>.008:
        raise RuntimeError('Arm model disagrees with current TCP')
    model=Model(robot)
    limits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    cloud=np.vstack([observe(folder,hand) for folder in (CAPTURE,START_ALIGN)])
    # Reserve the body volume behind the visible tail and below the shell roof.
    near_body=[]
    for along,side,z in itertools.product(np.arange(-.007,.115,.012),np.arange(-.042,.043,.010),np.arange(.045,.111,.012)):
        near_body.append(tail[:3]+along*f+side*across+np.array([0.,0.,z-tail[2]]))
    tree=cKDTree(np.vstack((cloud,near_body)))
    # Extra extension covers the camera mount and the full forward tips during roll.
    outline=(*tool_parts,(np.array([-.060,.038,-.102]),np.array([.060,.122,.031])))

    def joint_margin(q):
        transforms=[model_basis@item for item in forward(q,geometry)]
        tool=transforms[-1]@tool_offset
        margin=np.array([min(point_distance(tree,tool,*box) for box in outline)*1000.,
                         min(point_distance(tree,tf,*box) for tf,box in zip(transforms,links))*1000.,
                         reserve(q,limits)])
        return margin,tool

    def evaluate(start_pose, joints, route):
        q=np.array(joints)
        prev=start_pose
        metrics=np.full(3,np.inf)
        frames=[]
        for name,end in route:
            last_pose=None
            seed_start=q.copy()
            part_metrics=np.full(3,np.inf)
            for i,p in enumerate(samples(prev,end)):
                if i:
                    ok,solution=model.reachable(p.tolist(),q.tolist(),False)
                    if not ok or np.max(abs(q-np.asarray(solution)))>np.deg2rad(5.5):
                        return None,f'{name} inverse or discontinuity at {i}'
                    q=np.asarray(solution)
                margin,_=joint_margin(q)
                part_metrics=np.minimum(part_metrics,margin)
                if min(margin-[23.,24.,5.])<0.:
                    return None,f'{name} tool/arm/joint {margin.round(2).tolist()}'
                last_pose=p
            metrics=np.minimum(metrics,part_metrics)
            frames.append(dict(name=name,goal=end.tolist(),start_q=seed_start.tolist(),stop_q=q.tolist(),
                               margins=part_metrics.tolist()))
            prev=last_pose
        return dict(points=frames,end_q=q.tolist(),margins=metrics.tolist()),None

    def target_for(side,distance,azimuth,height,roll,look_side=0.,look_up=0.):
        aim=tail+.018*f+side*.025*across+.019*UP
        angle=np.deg2rad(azimuth)
        pos=aim+distance*(-np.cos(angle)*f+side*np.sin(angle)*across)+height*UP
        camera_z=aim-pos+look_side*across+look_up*UP
        camera_z/=np.linalg.norm(camera_z)
        camera_y=-UP+camera_z*(camera_z@UP)
        camera_y/=np.linalg.norm(camera_y)
        camera_x=np.cross(camera_y,camera_z)
        camera=np.eye(4)
        camera[:3,:3]=np.column_stack((camera_x,camera_y,camera_z))@Rotation.from_euler('z',roll,degrees=True).as_matrix()
        camera[:3,3]=pos
        return pose(camera@inverse(hand))

    history=ARCHIVE/'20261207T115246.791326Z'
    old_high=np.asarray(json.loads((history/'camera.jsonl').read_text().splitlines()[1])['tcp_pose_m_wxyz'])
    old_side=ARCHIVE/'20261207T114632.160249Z'
    old_side_q=np.asarray(read(history/'plan.json')['start_q'])
    old_press_pose=np.asarray(json.loads((old_side/'camera.jsonl').read_text().splitlines()[1])['tcp_pose_m_wxyz'])
    old_button=np.median([item['tail_power']['world_mm']
                          for item in read(old_side/'first_mounted_latch_world_measurement.json')['frames']],axis=0)*.001
    current_button=np.median([item['tail_world'][0] for item in rear_data],axis=0)
    registered_left=old_press_pose.copy()
    registered_left[:3]+=current_button-old_button
    carrier=read(ARCHIVE/'20261207T121731.501233Z/dual_latch_view_station_translation_estimate.json')
    old_tail=np.asarray(carrier['tail_world_nominal_m'])
    stage=old_high.copy()
    stage[:2]+=tail[:2]-old_tail[:2]

    def fixed_joints(goal,seed_list):
        answers=[]
        for seed in seed_list:
            valid,found=model.reachable(goal.tolist(),np.asarray(seed).tolist(),False)
            if valid:
                q=np.asarray(found)
                for _ in range(12):
                    if reserve(q,limits)>=9.5:
                        break
                    model.Update(q.tolist(),[0.]*7)
                    tangent=null_space(model.J('tool'))[:,0]
                    nearby=[]
                    for sign in (-1.,1.):
                        yes,solution=model.reachable(goal.tolist(),(q+sign*np.deg2rad(1.25)*tangent).tolist(),False)
                        if yes:
                            nearby.append(np.asarray(solution))
                    if not nearby:
                        break
                    better=max(nearby,key=lambda x:reserve(x,limits))
                    if reserve(better,limits)<reserve(q,limits)+.06:
                        break
                    q=better
                if reserve(q,limits)>5.5 and all(np.max(abs(q-prev))>.04 for prev in answers):
                    answers.append(q)
        return answers

    def check_joint(q_from,q_to,name,pose_goal,*,base_clear=23.,diagnostic=False):
        mins=np.full(3,np.inf)
        p_min_z=1.
        p_max_near=-np.inf
        for u in np.linspace(0.,1.,max(17,int(np.ceil(max(abs(q_to-q_from))/.02))+1)):
            margins,tf=joint_margin(q_from+u*(q_to-q_from))
            mins=np.minimum(mins,margins)
            p_min_z=min(p_min_z,float(tf[2,3]))
            p_max_near=max(p_max_near,float((tf[:3,3]-tail)@f))
            if min(margins-[base_clear,24.,5.3])<0. or p_min_z<.066:
                if diagnostic:
                    print('joint rejection',name,round(float(u),2),margins.round(1).tolist(),
                          round(p_min_z*1000.,1),round(p_max_near*1000.,1),flush=True)
                return None
        return dict(name=name,goal=pose_goal.tolist(),start_q=q_from.tolist(),stop_q=q_to.tolist(),
                    margins=mins.tolist(),space='joint')

    def joint_views(high,common,side,label):
        q_home=np.asarray(common['end_q'])
        home_seeds=(q_home,read(history/'opposite_view_high_rear_check.json')['start_q'],old_side_q)
        base_views=((.230,42.,.062,90.),(.218,39.,.066,90.),(.215,34.,.066,90.),
                    (.238,40.,.048,90.),(.253,39.,.075,90.),(.258,44.,.052,-90.),
                    (.284,43.,.055,-90.),(.27,43.,.062,90.),(.272,49.,.059,90.),
                    (.282,44.,.055,0.),(.300,40.,.070,90.),(.293,35.,.062,90.),
                    (.247,36.,.059,100.),(.249,36.,.069,76.),(.280,33.,.065,76.))
        view_options=[]
        if label=='left':
            for back,up,cross in itertools.product((0.,.022,.044,.065),(.0,.025,.05),(.0,.012,-.015)):
                end=registered_left.copy()
                end[:3]+=-back*f+up*UP+cross*across
                camera=from_wxyz(end)@hand
                ray=tail-camera[:3,3]
                dist=np.linalg.norm(ray)
                a=np.rad2deg(np.arctan2(abs(ray@across),ray@f))
                view_options.append((end,dist,a,camera[2,3]-tail[2],90.,0.,0.))
        for dist,a,h,roll in base_views:
            for look_side,look_up in ((0.,0.),(side*.032,-.032),(-side*.032,-.032),
                                      (side*.034,.034),(-side*.034,.034),(0.,-.048),(0.,.048)):
                end=target_for(side,dist,a,h,roll,look_side,look_up)
                view_options.append((end,dist,a,h,roll,look_side,look_up))
        for end,dist,a,h,roll,look_side,look_up in view_options:
            if end[2]<.067 or end[2]>.260:
                continue
            for q_target in fixed_joints(end,home_seeds):
                if np.max(abs(q_target-q_home))>np.deg2rad(133.):
                    continue
                candidate=check_joint(q_home,q_target,label+'_joint_view',end)
                if candidate:
                    reverse=check_joint(q_target,q_home,label+'_joint_return',high)
                    if reverse:
                        print('CHECKED',label,'joint branch',dist,a,roll,look_side,look_up,
                              candidate['margins'],flush=True)
                        return dict(angle_deg=a,stand_off_m=dist,elevation_m=h,roll_deg=roll,
                                    aim_adjustment_m=[look_side,look_up],
                                    outward=dict(points=[candidate],margins=candidate['margins']),
                                    reverse=dict(points=[reverse],margins=reverse['margins']))
        return None

    failed=[]
    for high in (np.r_[start[:2]-.019*f[:2],.230,start[3:]],
                 np.r_[start[:2]-.019*f[:2],.202,old_high[3:]]):
        lift=start.copy()
        lift[2]=high[2]
        common,why=evaluate(start,q_start,[('rear_lift',lift),('rear_stage',high)])
        if common is None:
            failed.append(dict(common=high.tolist(),why=why))
            continue
        print('CHECKED common',high.round(4).tolist(),common['margins'],flush=True)
        side_results={}
        for label,side in (('left',1.),('right',-1.)):
            settings=[(.230,39.,.066,90.),(.214,34.,.066,90.),(.232,42.,.063,90.),
                      (.231,45.,.085,90.),(.248,40.,.068,90.),(.224,42.,.065,0.),
                      (.229,39.,.066,-90.),(.255,47.,.055,90.),(.276,47.,.060,90.),
                      (.253,43.,.055,-90.),(.269,43.,.054,-90.),(.292,45.,.062,-90.),
                      (.264,44.,.066,0.),(.290,45.,.067,0.),(.293,40.,.073,90.),(.280,40.,.085,-90.)]
            for distance,a,h,roll in settings:
                end=target_for(side,distance,a,h,roll)
                if end[2]<.067 or end[2]>.260 or np.linalg.norm(end[:3]-start[:3])>.37:
                    continue
                above=end.copy()
                above[2]=max(end[2]+.040,high[2])
                slide=above.copy()
                slide[3:]=high[3:]
                route=[(label+'_high_slide',slide),(label+'_high_turn',above),(label+'_observe',end)]
                checked,cause=evaluate(high,np.asarray(common['end_q']),route)
                if checked is None:
                    failed.append(dict(side=label,angles=[a,h,roll],why=cause))
                    continue
                back_route=[(label+'_rise',above),(label+'_turn_back',slide),(label+'_rear_home',high)]
                reverse,cause=evaluate(end,np.asarray(checked['end_q']),back_route)
                if reverse is None or np.max(abs(np.array(reverse['end_q'])-common['end_q']))>np.deg2rad(4.):
                    failed.append(dict(side=label,angles=[a,h,roll],why=cause or 'return branch changes'))
                    continue
                side_results[label]=dict(angle_deg=a,stand_off_m=distance,elevation_m=h,roll_deg=roll,
                                         outward=checked,reverse=reverse)
                print('CHECKED',label,'Cartesian',a,checked['margins'],flush=True)
                break
            if label not in side_results:
                print('Cartesian options rejected for',label,failed[-4:],flush=True)
                fallback=joint_views(high,common,side,label)
                if fallback:
                    side_results[label]=fallback
        if side_results:
            report=dict(start_tcp=start.tolist(),start_q=q_start.tolist(),capture=str(CAPTURE),
                        body_tail_world_m=tail.tolist(),geometry_frames=rear_data,
                        common=common,views=side_results,rejected=failed[-30:])
            if len(side_results)==2:
                return report
            partial=report
    if 'partial' in locals():
        return partial
    raise RuntimeError(f'Cannot check a side route: {failed[-16:]}')


def execute(arm,report):
    r=arm.robot
    initial,q=ordinary_start(arm,CAPTURE)
    if not within(initial,np.asarray(report['start_tcp']),.0006,.008) or np.max(abs(q-report['start_q']))>np.deg2rad(.22):
        raise RuntimeError('Fresh robot start no longer matches the camera plan')
    limits=read(LIMITS)
    qlimits=np.asarray(r.info().q_min),np.asarray(r.info().q_max)
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.GATE_POSITION=.0013
    runner.GATE_ANGLE=.018
    runner.guard_jaws=lambda port,reconnect_idle=False: open_status(port,startup=reconnect_idle)
    config=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.12,
                   max_force_change_n=limits['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                               [limits['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    out=new_directory(OUT)
    print('OUTPUT',out,flush=True)
    (out/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
    serial=read(CAPTURE/'device_readback.json')['camera_serial']
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**data):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data.get('segment',data.get('view',data.get('detail',''))),flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port:
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    if camera.metadata['serial']!=serial:
                        raise RuntimeError('Unexpected wrist camera')
                    scores=agreement(camera,CAPTURE/'rgb/002.png',(275,285,123,104))
                baseline=runner.baseline(r,Mode.IDLE,initial,port)
                log('preflight',same_scene_scores=scores,gripper=open_status(port),baseline_world=baseline.tolist(),limits=limits)

                def guard(robot,mode):
                    s=robot_sample(robot,mode)
                    force,torque=s['wrench'][:3],s['wrench'][3:]
                    delta=s['wrench']-baseline
                    if (max(abs(force))>=limits['absolute_axis_force_stop_n'] or
                        np.linalg.norm(delta[:3])>=limits['force_change_stop_n'] or
                        max(abs(torque))>=limits['absolute_axis_torque_stop_nm'] or
                        np.linalg.norm(delta[3:])>=limits['torque_change_stop_nm']):
                        raise RuntimeError('Configured contact wrench limit reached')
                    if reserve(np.asarray(robot.states().q),qlimits)<4.7:
                        raise RuntimeError('Joint reached the reserved margin')
                    return s

                def check_branch(joints,where,limit=5.):
                    if np.max(abs(np.asarray(r.states().q)-joints))>np.deg2rad(limit):
                        raise RuntimeError(f'Unexpected joint branch at {where}')

                hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
                clouds=np.vstack([observe(folder,hand) for folder in (CAPTURE,START_ALIGN)])
                tail=np.asarray(report['body_tail_world_m'])
                f=np.asarray(read(START_ALIGN/'plan.json')['geometry']['guide_forward_world'])
                across=np.cross(UP,f)
                body=np.array([tail+along*f+side*across+(height-tail[2])*UP
                               for along,side,height in itertools.product(np.arange(-.007,.115,.012),
                                      np.arange(-.042,.043,.010),np.arange(.045,.111,.012))])
                world_obstacles=cKDTree(np.vstack((clouds,body)))
                geometry,arm_boxes=load_geometry(RESOURCE)
                tool_offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
                bias=from_wxyz(initial)@inverse(forward(q,geometry)[-1]@tool_offset)
                envelope=(*tool_parts,(np.array([-.060,.038,-.102]),np.array([.060,.122,.031])))

                def verify_joint_path(before,target):
                    mins=np.full(3,np.inf)
                    for u in np.linspace(0.,1.,max(19,int(np.ceil(max(abs(target-before))/.018))+1)):
                        trial=before+u*(target-before)
                        frames=[bias@frame for frame in forward(trial,geometry)]
                        tool=frames[-1]@tool_offset
                        margins=np.array([min(point_distance(world_obstacles,tool,*box) for box in envelope)*1000.,
                              min(point_distance(world_obstacles,frame,*box) for frame,box in zip(frames,arm_boxes))*1000.,
                              reserve(trial,qlimits)])
                        mins=np.minimum(mins,margins)
                        if min(margins-[23.,24.,5.3])<0. or tool[2,3]<.066:
                            raise RuntimeError(f'Actual-start branch failed clearance at {u:.2f}: {margins.round(2)}')
                    return mins.tolist()

                def move_joint(item):
                    before=np.asarray(r.states().q)
                    check_branch(item['start_q'],item['name'],3.5)
                    target=np.asarray(item['stop_q'])
                    runtime_margins=verify_joint_path(before,target)
                    start_pose=np.asarray(r.states().tcp_pose)
                    goal=np.asarray(item['goal'])
                    mode=Mode.NRT_JOINT_POSITION
                    joint_delta=target-before
                    duration=max(5.,float(np.max(abs(joint_delta))/.045),
                                 float(np.linalg.norm(goal[:3]-start_pose[:3])/.010))
                    speeds=np.maximum(abs(joint_delta)/duration,.00025)
                    try:
                        r.SwitchMode(mode)
                        guard(r,mode)
                        open_status(port)
                        r.SendJointPosition(target.tolist(),[0.]*7,[0.]*7,speeds.tolist(),
                                            np.maximum(speeds*2.3,.001).tolist())
                        log('joint_view_start',segment=item['name'],minimum_margins=runtime_margins)
                        deadline=time.monotonic()+duration+8.
                        next_jaw=0.
                        steady=0
                        while time.monotonic()<deadline:
                            s=guard(r,mode)
                            q=np.asarray(r.states().q)
                            u=np.clip((q-before)@joint_delta/(joint_delta@joint_delta),0.,1.)
                            deviation=float(np.rad2deg(np.max(abs(q-before-u*joint_delta))))
                            log('feedback',segment=item['name'],tcp=s['tcp_pose_m_wxyz'].tolist(),
                                wrench_world=s['wrench'].tolist(),joint_line_error_deg=deviation)
                            if deviation>.65:
                                raise RuntimeError(f'Arm left checked joint sweep by {deviation:.2f} deg')
                            if time.monotonic()>=next_jaw:
                                next_jaw=time.monotonic()+.15
                                open_status(port)
                            settled=(np.max(abs(q-target))<np.deg2rad(.13)
                                     and np.linalg.norm(s['tcp_vel'][:3])<.001
                                     and np.linalg.norm(s['tcp_vel'][3:])<.014
                                     and within(s['tcp_pose_m_wxyz'],goal,.0015,.018))
                            steady=steady+1 if settled else 0
                            if steady>=6:
                                return
                            time.sleep(.025)
                        raise TimeoutError(f'{item["name"]} did not settle')
                    finally:
                        r.Stop()
                        until=time.monotonic()+2.
                        while r.connected() and (not r.stopped() or r.mode()!=Mode.IDLE) and time.monotonic()<until:
                            time.sleep(.025)
                        if not r.connected() or not r.stopped() or r.mode()!=Mode.IDLE:
                            raise RuntimeError('Unable to confirm stationary IDLE')
                        log('stop_confirmed',segment=item['name'],pose=list(r.states().tcp_pose))

                def move(points):
                    for joint,group in itertools.groupby(points,key=lambda p:p.get('space')=='joint'):
                        if joint:
                            for item in group:
                                move_joint(item)
                            continue
                        with motion_mode(r,Mode,True,config,log) as mode:
                            for item in group:
                                state=guard(r,mode)
                                actual=state['tcp_pose_m_wxyz']
                                check_branch(item['start_q'],item['name'])
                                if differences(actual,np.array(item['goal']))[0]<.0004 and differences(actual,np.array(item['goal']))[1]<.005:
                                    continue
                                r.SetNullSpacePosture(np.asarray(r.states().q).tolist())
                                r.SetNullSpaceObjectives(0.,0.,1.)
                                runner.LINEAR_SPEED=.010 if ('observe' in item['name'] or 'retreat' in item['name']) else .012
                                runner.execute(r,actual,np.array(item['goal']),item['name'],baseline,config,port,log)
                                check_branch(item['stop_q'],item['name'])

                def capture(label):
                    folder=out/label
                    folder.mkdir()
                    for profile in (HD,PROFILE):
                        destination=folder/('hd' if profile==HD else 'standard')
                        destination.mkdir()
                        try:
                            with closing(Orbbec(profile[2],exact_rgb=profile,exact_depth=profile)) as camera:
                                if camera.metadata['serial']!=serial:
                                    raise RuntimeError('Unexpected wrist camera at side view')
                                save_snapshot(camera,destination,robot=arm,timeout_s=12)
                            log('captured',view=label,folder=str(destination),actual_tcp=list(r.states().tcp_pose),
                                gripper=open_status(port,startup=True))
                            return destination
                        except (RuntimeError,OSError,TimeoutError) as exc:
                            log('camera_retry',view=label,detail=str(exc))
                    raise RuntimeError(f'No synchronized RGB-D on the {label} side')

                guard(r,Mode.IDLE)
                runner.robot_sample=guard
                points=report['common']['points']
                views=list(report['views'].items())
                for i,(label,view) in enumerate(views):
                    move(points+view['outward']['points'])
                    capture(label)
                    points=view['reverse']['points']
                log('finished',stationary=r.stopped(),mode=r.mode().name)
        except BaseException as e:
            log('aborted',detail=str(e))
            raise


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--move',action='store_true')
    options=args.parse_args()
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    if options.move:
        execute(arm,read(PLAN))
    else:
        report=planner(arm)
        PLAN.write_text(json.dumps(report,indent=2)+'\n')
        print('Plan:',PLAN,flush=True)
        print(json.dumps({label:{'angle_deg':r['angle_deg'],'roll_deg':r['roll_deg'],
                       'margins':r['outward']['margins'],
                       'points':[p['name'] for p in r['outward']['points']]}
                        for label,r in report['views'].items()},indent=2),flush=True)

if __name__=='__main__':
    main()
