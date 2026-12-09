"""Return from the right photographic stop along checked open-jaw segments."""
from contextlib import closing
import json
from pathlib import Path
import signal
import time

import numpy as np
from flexivrdk import Mode
from scipy.spatial import cKDTree

from air3s_new_station_align_20261208 import (
    ARCHIVE, HAND_EYE, LIMITS, RESOURCE, agreement, ordinary_start, read)
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_prepare_for_guided_insertion_plan import observe,reserve,tool_parts
from policy.deployment.hand_eye import from_wxyz,inverse,require_horizontal_guide_alignment
from policy.deployment.live_approach import robot_sample
from policy.deployment.pick_place import within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

VIEW=ARCHIVE/'20261208T034339.066441Z'
PREP=ARCHIVE/'20261208T033233.442542Z'
LIVE=Path('/tmp/air3s-live-scene-20261204/20261208T035019.798580Z')
OUT=Path('/tmp/air3s-return-preparation-20261208')


def interrupted(signum,_):
    raise InterruptedError(f'Stop signal {signum}')


def make_plan(arm):
    robot=arm.robot
    pose,q0=ordinary_start(arm,LIVE)
    prior=read(VIEW/'plan.json')
    halt=read(VIEW/'right/halt_hd/device_readback.json')
    if not within(pose,np.array(halt['robot_after']['tcp_pose_m_wxyz']),.001,.01):
        raise RuntimeError('Current arm is outside the recorded right-side stop')
    saw=prior['views']['right']['outward']['points'][0]
    stage_q=np.array(saw['start_q'])
    side_q=np.array(saw['stop_q'])
    d=side_q-stage_q
    fraction=float((q0-stage_q)@d/(d@d))
    deviation=float(np.max(abs(q0-stage_q-fraction*d)))
    if not .08<fraction<1.01 or deviation>np.deg2rad(.6):
        raise RuntimeError('Current arm does not lie on the checked outbound joint path')
    prepared=read(PREP/'result.json')
    goal=np.array(prepared['tcp'])
    lift=prior['common']['points'][0]
    stage=prior['common']['points'][-1]
    targets=[('right_wrist_relief',q0+min(.065,fraction/6.)*(stage_q-q0),None),
             ('right_to_rear_high',stage_q,np.array(stage['goal'])),
             ('rear_center_high',np.array(lift['stop_q']),np.array(lift['goal'])),
             ('lower_to_preparation',np.array(prepared['q_rad']),goal)]

    h=np.array(read(HAND_EYE)['T_camera_to_gripper'])
    geom,link_bounds=load_geometry(RESOURCE)
    flange=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    model_to_world=from_wxyz(pose)@inverse(forward(q0,geom)[-1]@flange)
    if np.linalg.norm(model_to_world[:3,3])>.008:
        raise RuntimeError('Collision model disagrees with measured start')
    extension=(np.array([-.060,.038,-.102]),np.array([.060,.122,.031]))
    boxes=(*tool_parts,extension)
    points=[]
    for folder in (LIVE,PREP,VIEW/'left/hd',VIEW/'right/halt_hd'):
        cloud=observe(folder,h)
        middle=json.loads((folder/'camera.jsonl').read_text().splitlines()[1])
        camera_tcp=from_wxyz(middle['tcp_pose_m_wxyz'])
        local=(cloud-camera_tcp[:3,3])@camera_tcp[:3,:3]
        own=np.zeros(len(cloud),bool)
        for lower,upper in boxes:
            own|=np.all((local>=lower-.008)&(local<=upper+.008),axis=1)
        points.append(cloud[~own])
    tree=cKDTree(np.vstack(points))
    limits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    sections=[]
    before=q0
    for name,end,end_pose in targets:
        margin=np.full(3,np.inf)
        for u in np.linspace(0.,1.,max(35,int(np.ceil(max(abs(end-before))/.014))+1)):
            q=before+u*(end-before)
            transforms=[model_to_world@link for link in forward(q,geom)]
            tool=transforms[-1]@flange
            local=np.array((min(point_distance(tree,tool,*box) for box in boxes)*1000.,
                            min(point_distance(tree,t,*box) for t,box in zip(transforms,link_bounds))*1000.,
                            reserve(q,limits)))
            margin=np.minimum(margin,local)
            if min(local-[23.,24.,5.])<0. or tool[2,3]<.063:
                raise RuntimeError(f'{name} at {u:.2f}, tool/arm/joint clearance {local.round(2)}')
        local_end=model_to_world@forward(end,geom)[-1]@flange
        if end_pose is None:
            position=local_end[:3,3]
        else:
            position=end_pose[:3]
            if np.linalg.norm(local_end[:3,3]-position)>.004:
                raise RuntimeError(f'Joint route disagrees with recorded {name} endpoint')
        sections.append(dict(name=name,start_q=before.tolist(),goal_q=end.tolist(),goal_xyz=position.tolist(),
                             full_goal_pose=None if end_pose is None else end_pose.tolist(),margins=margin.tolist()))
        before=end
    events=[json.loads(row) for row in (VIEW/'motion_events.jsonl').read_text().splitlines()]
    baseline=next(e['baseline_world'] for e in events if e['event']=='preflight')
    return dict(capture=str(LIVE),start_tcp=pose.tolist(),start_q=q0.tolist(),
                source_plan=str(VIEW/'plan.json'),sections=sections,original_unloaded_wrench_world=baseline,
                recorded_preparation_tcp=goal.tolist(),observed_right_path_fraction=fraction)


def move(arm,plan):
    robot=arm.robot
    limits=read(LIMITS)
    qrange=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    original=np.asarray(plan['original_unloaded_wrench_world'])
    check_camera()
    out=new_directory(OUT)
    print('OUTPUT',out,flush=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    signals=(signal.SIGTERM,signal.SIGHUP)
    for sig in signals:
        signal.signal(sig,interrupted)
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**values):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**values),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,values.get('section',values.get('detail','')),flush=True)

        def guard(mode):
            s=robot_sample(robot,mode)
            w=s['wrench']
            changes=w-original
            tests=(float(np.max(abs(w[:3]))),float(np.linalg.norm(changes[:3])),
                   float(np.max(abs(w[3:]))),float(np.linalg.norm(changes[3:])))
            ceilings=tuple(limits[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                               'absolute_axis_torque_stop_nm','torque_change_stop_nm'))
            if any(x>=y for x,y in zip(tests,ceilings)):
                log('wrench_stop',wrench_world=w.tolist(),metrics=tests,limits=ceilings)
                raise RuntimeError('Configured force or torque protection reached on retreat')
            if reserve(np.asarray(robot.states().q),qrange)<4.7:
                raise RuntimeError('Joint reserve fell below the checked margin')
            return s

        try:
            with serial_port('/dev/ttyUSB0') as port:
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    if camera.metadata['serial']!=read(LIVE/'device_readback.json')['camera_serial']:
                        raise RuntimeError('Unexpected wrist camera')
                    scores=agreement(camera,LIVE/'rgb/002.png',(305,185,125,194))
                pose,q=ordinary_start(arm,LIVE)
                if not within(pose,np.array(plan['start_tcp']),.00055,.008) or np.max(abs(q-plan['start_q']))>np.deg2rad(.16):
                    raise RuntimeError('Current posture changed after the checked plan')
                jaw=open_status(port,startup=True)
                state=guard(Mode.IDLE)
                log('preflight',wrench_world=state['wrench'].tolist(),open_jaw=jaw['position_raw'],
                    same_scene_scores=scores,limits=limits)
                before_force=np.linalg.norm(state['wrench'][:3]-original[:3])
                mode=Mode.NRT_JOINT_POSITION
                try:
                    robot.SwitchMode(mode)
                    for i,seg in enumerate(plan['sections']):
                        q_now=np.asarray(robot.states().q)
                        dest=np.array(seg['goal_q'])
                        if np.max(abs(q_now-np.array(seg['start_q'])))>np.deg2rad(.25):
                            raise RuntimeError(f'Current joints differ from checked path before {seg["name"]}')
                        delta=dest-q_now
                        start_tcp=guard(mode)['tcp_pose_m_wxyz']
                        step_distance=np.linalg.norm(np.asarray(seg['goal_xyz'])-start_tcp[:3])
                        linear_speed=.007 if i in (0,3) else .010
                        duration=max(2.,float(np.max(abs(delta))/.044),float(step_distance/linear_speed))
                        speed=np.maximum(abs(delta)/duration,.0002)
                        robot.SendJointPosition(dest.tolist(),[0.]*7,[0.]*7,speed.tolist(),
                                                np.maximum(speed*2.4,.001).tolist())
                        log('segment_start',section=seg['name'],margins=seg['margins'])
                        deadline=time.monotonic()+duration+9.
                        next_jaw=0.
                        steady=0
                        while time.monotonic()<deadline:
                            sampled=guard(mode)
                            qs=np.asarray(robot.states().q)
                            fraction=np.clip((qs-q_now)@delta/(delta@delta),0.,1.)
                            error=float(np.rad2deg(np.max(abs(qs-q_now-fraction*delta))))
                            log('feedback',section=seg['name'],tcp=sampled['tcp_pose_m_wxyz'].tolist(),
                                wrench_world=sampled['wrench'].tolist(),joint_line_error_deg=error)
                            if error>.55:
                                raise RuntimeError(f'Swept joint route deviated by {error:.2f} degrees')
                            if time.monotonic()>=next_jaw:
                                open_status(port)
                                next_jaw=time.monotonic()+.14
                            calm=(np.max(abs(qs-dest))<np.deg2rad(.12)
                                  and np.linalg.norm(sampled['tcp_vel'][:3])<.001
                                  and np.linalg.norm(sampled['tcp_vel'][3:])<.013)
                            steady=steady+1 if calm else 0
                            if steady>=5:
                                if seg['full_goal_pose'] is not None and not within(sampled['tcp_pose_m_wxyz'],
                                                        np.asarray(seg['full_goal_pose']),.0014,.018):
                                    raise RuntimeError(f'{seg["name"]} did not reach the saved stop')
                                log('segment_complete',section=seg['name'],tcp=sampled['tcp_pose_m_wxyz'].tolist())
                                if i==0:
                                    after_force=np.linalg.norm(sampled['wrench'][:3]-original[:3])
                                    log('retreat_load_check',before_force_change_n=float(before_force),
                                        after_force_change_n=float(after_force))
                                    if before_force>5. and after_force>before_force+.5:
                                        raise RuntimeError('Short reverse increased the persistent lateral load')
                                break
                            time.sleep(.025)
                        else:
                            raise TimeoutError(f'{seg["name"]} did not reach the checked stop')
                finally:
                    robot.Stop()
                    end=time.monotonic()+2.
                    while robot.connected() and (not robot.stopped() or robot.mode()!=Mode.IDLE) and time.monotonic()<end:
                        time.sleep(.025)
                    if not robot.connected() or not robot.stopped() or robot.mode()!=Mode.IDLE:
                        raise RuntimeError('Cannot confirm the robot stopped in IDLE')
                    log('stop_confirmed',tcp=list(robot.states().tcp_pose))
                final=guard(Mode.IDLE)
                target=np.asarray(plan['recorded_preparation_tcp'])
                if not within(final['tcp_pose_m_wxyz'],target,.0014,.018):
                    raise RuntimeError('Final TCP is outside the saved preparation point tolerance')
                fit=require_horizontal_guide_alignment(final['tcp_pose_m_wxyz'],read(PREP/'plan.json')['geometry'],limits)
                result=dict(status='returned_to_preparation',tcp=final['tcp_pose_m_wxyz'].tolist(),
                            q_rad=list(robot.states().q),gripper=open_status(port,startup=True),
                            tcp_error_mm=float(np.linalg.norm(final['tcp_pose_m_wxyz'][:3]-target[:3])*1000.),
                            alignment=fit,wrench_world=final['wrench'].tolist())
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    save_snapshot(camera,out,robot=arm)
                log('finished',**result)
        except BaseException as e:
            log('aborted',detail=str(e))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan=make_plan(arm)
    print('CHECKED',[(r['name'],r['margins']) for r in plan['sections']],flush=True)
    move(arm,plan)
