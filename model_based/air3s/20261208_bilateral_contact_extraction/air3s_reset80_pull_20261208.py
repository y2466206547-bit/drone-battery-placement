"""Extend the first Air 3S extraction stroke while retaining the tab grip."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
import argparse
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_modelbased_bilateral_repeat_20261208 import (
    CameraStream,ExtractionVision,grayscale,image_agreement)
from air3s_new_station_align_20261208 import ARCHIVE,HAND_EYE,LIMITS,RESOURCE,read
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance,sample_poses
from air3s_prepare_for_guided_insertion_plan import observe,reserve,tool_parts
from policy.deployment.hand_eye import from_wxyz,inverse,require_horizontal_guide_alignment
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,ready_gripper
from teaching.probe_robotiq_2f_status import read_status_registers,serial_port
from teaching.record import new_directory

HELD=ARCHIVE/'20261208T051928.947022Z'
START_CONTEXT=ARCHIVE/'20261208T051810.483831Z'
PREP_VIEW=ARCHIVE/'20261208T035159.758107Z'
VIEWS=ARCHIVE/'20261208T034339.066441Z'
OUT=Path('/tmp/air3s-extended-initial-pull-20261208')
TARGET_MM=80.
REFERENCE_HOLD=ARCHIVE/'20261208T051928.947022Z'
OUT=Path('/tmp/air3s-reset80-pull-20261208')


def preflight(arm,settings):
    robot=arm.robot
    start=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
    q0=np.asarray(robot.states().q)
    before=read(HELD/'result.json')
    metadata=read(HELD/'manifest.json')
    if (robot.busy() or not robot.stopped() or robot.recovery() or
        metadata['devices']['robot']['tool_readback']!=arm.metadata['tool_readback'] or
        not within(start,np.array(before['robot_tcp']),.0007,.008) or
        np.max(abs(q0-before['q_rad']))>np.deg2rad(.25)):
        raise RuntimeError('Current robot state differs from the checked closed position')
    guide=read(HELD/'plan.json')['guide']
    f=np.asarray(guide['guide_forward_world'])
    stop=start.copy()
    stop[:3]-=TARGET_MM*.001*f
    h=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    geometry,bounds=load_geometry(RESOURCE)
    offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias=from_wxyz(start)@inverse(forward(q0,geometry)[-1]@offset)
    if np.linalg.norm(bias[:3,3])>.008:
        raise RuntimeError('Open-loop route model disagrees with the actual configured TCP')
    scenes=(HELD,START_CONTEXT,PREP_VIEW,VIEWS/'left/hd',VIEWS/'right/halt_hd')
    tree=cKDTree(np.vstack([observe(s,h) for s in scenes]))
    model=Model(robot)
    limits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    q=q0.copy()
    clear=np.full(3,np.inf)
    for pose in (start,*sample_poses(start,stop)):
        ok,sol=model.reachable(pose.tolist(),q.tolist(),False)
        if not ok or np.max(abs(np.asarray(sol)-q))>np.deg2rad(4.):
            raise RuntimeError('The checked IK branch cannot follow the extended guide')
        q=np.asarray(sol)
        frames=[bias@link for link in forward(q,geometry)]
        gaps=np.array([min(point_distance(tree,frames[-1]@offset,*part) for part in tool_parts)*1000.,
                       min(point_distance(tree,fp,*part) for fp,part in zip(frames,bounds))*1000.,
                       reserve(q,limits)])
        clear=np.minimum(clear,gaps)
        if min(gaps-[3.2,22.,5.])<0.:
            raise RuntimeError(f'Insufficient clearance at {pose[:3].round(4)}: {gaps.round(2)}')
    return dict(start_tcp=start.tolist(),start_q=q0.tolist(),goal_tcp=stop.tolist(),guide=guide,
                expected_opening_raw=before['gripper']['position_raw'],planned_distance_mm=TARGET_MM,
                margins=clear.tolist(),camera_serial=metadata['devices']['camera']['serial'],
                limits=settings,alignment=require_horizontal_guide_alignment(start,guide,settings))


def execute(arm,plan):
    robot=arm.robot
    start=np.asarray(plan['start_tcp'])
    stop=np.asarray(plan['goal_tcp'])
    f=np.array(plan['guide']['guide_forward_world'])
    limits=plan['limits']
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    config=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.08,
                   max_force_change_n=limits['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                               [limits['absolute_axis_torque_stop_nm']]*3)
    runner.GATE_POSITION=.00075
    runner.GATE_ANGLE=.009
    runner.LINEAR_SPEED=.0025
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    out=new_directory(OUT)
    print('OUTPUT',out,flush=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    reference=cv2.imread(str(HELD/'rgb/002.png'),cv2.IMREAD_GRAYSCALE)
    previous=cv2.imread(str(REFERENCE_HOLD/'rgb/002.png'),cv2.IMREAD_GRAYSCALE)
    points=np.array([(275.,362.),(397.,362.),(346.,433.)],np.float32).reshape(-1,1,2)
    mapped,valid,_=cv2.calcOpticalFlowPyrLK(previous,reference,points,None,winSize=(25,25),maxLevel=3)
    recovered,reverse,_=cv2.calcOpticalFlowPyrLK(reference,previous,mapped,None,winSize=(25,25),maxLevel=3)
    if not (np.all(valid) and np.all(reverse) and np.max(np.linalg.norm(recovered[:,0]-points[:,0],axis=1))<1.1):
        raise RuntimeError('Current held pose does not provide three repeatable visual features')
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**details):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**details),allow_nan=False)+'\n')
            if event not in ('feedback','vision'):
                print(event,details.get('detail',details.get('distance_mm','')),flush=True)

        def held(port,*,reconnect_idle=False):
            checkpoint=read_status_registers(port,9)
            expiration=time.monotonic()+.9
            while True:
                if (checkpoint['gOBJ']!=2 or checkpoint['requested_position_raw']!=154 or
                    not abs(checkpoint['position_raw']-plan['expected_opening_raw'])<=2 or not checkpoint['activation_bit'] or
                    checkpoint['gSTA']!=3 or checkpoint['gFLT'] not in ('0x00','0x09')):
                    raise RuntimeError(f'Held grip disagrees with the accepted tab grip: {checkpoint}')
                if ready_gripper(checkpoint):
                    return checkpoint
                if not reconnect_idle or time.monotonic()>expiration:
                    raise RuntimeError('Held gripper communications did not recover')
                time.sleep(.035)
                checkpoint=read_status_registers(port,9)

        try:
            with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                if camera.metadata['serial']!=plan['camera_serial']:
                    raise RuntimeError('Unexpected wrist camera serial')
                vision=ExtractionVision(camera.metadata)
                vision.gray=reference
                vision.targets=mapped
                with CameraStream(camera,vision) as images:
                    time.sleep(1.45)
                    images.healthy()
                    score=image_agreement(grayscale(images.frame),reference,(253,312,413,451))
                    if score<.92:
                        raise RuntimeError(f'The aircraft or battery moved since the held pose ({score:.3f})')
                    cv2.imwrite(str(out/'initial_held.png'),images.frame['rgb_image'])
                    first_jaw=held(port,reconnect_idle=True)
                    images.track=True
                    start_wait=time.monotonic()+1.5
                    while images.measure is None and time.monotonic()<start_wait:
                        images.healthy()
                        time.sleep(.025)
                    if images.measure is None:
                        raise RuntimeError('Cannot track the held battery and stationary airframe before pull')
                    start_depth=images.measure[1]
                    runner.guard_jaws=held
                    baseline=runner.baseline(robot,Mode.IDLE,start,port)
                    log('preflight',jaw=first_jaw,reference_image_agreement=score,initial_depth_mm=start_depth.tolist(),
                        force_baseline_world=baseline.tolist(),limits=limits)
                    peak=np.zeros(4)
                    last=0
                    vision_change=None

                    def guard(r,mode):
                        nonlocal last,vision_change
                        s=robot_sample(r,mode)
                        force,torque=s['wrench'][:3],s['wrench'][3:]
                        wrench_values=(np.max(abs(force)),np.linalg.norm(force-baseline[:3]),
                                       np.max(abs(torque)),np.linalg.norm(torque-baseline[3:]))
                        np.maximum(peak,wrench_values,out=peak)
                        if any(a>=b for a,b in zip(wrench_values,(
                                limits['absolute_axis_force_stop_n'],limits['force_change_stop_n'],
                                limits['absolute_axis_torque_stop_nm'],limits['torque_change_stop_nm']))):
                            log('wrench_stop',wrench_world=s['wrench'].tolist())
                            raise RuntimeError('Configured force or torque protection reached')
                        if reserve(np.asarray(r.states().q),qlimits)<4.5:
                            raise RuntimeError('Joint margin below the checked limit')
                        images.healthy()
                        measurement=images.measure
                        if measurement is None or time.monotonic_ns()-measurement[0]>800_000_000:
                            raise RuntimeError('Battery or airframe tracking is stale')
                        stamp,measured,_=measurement
                        travel=float((start[:3]-s['tcp_pose_m_wxyz'][:3])@f)*1000.
                        if stamp!=last:
                            change=measured-start_depth
                            battery_axial=float(change[2])
                            body_axial=float(np.mean(change[:2]))
                            vision_change=body_axial-battery_axial
                            log('vision',distance_mm=travel,battery_relative_mm=vision_change,
                                camera_held_battery_shift_mm=battery_axial,camera_airframe_shift_mm=body_axial)
                            if (travel>=10. and (vision_change<max(2.5,travel-9.) or abs(battery_axial)>6.)):
                                raise RuntimeError(f'Battery is not withdrawing independently: TCP {travel:.2f} mm, battery {vision_change:.2f} mm')
                            last=stamp
                        return s

                    try:
                        with motion_mode(robot,Mode,True,config,log) as mode:
                            robot.SetNullSpacePosture(np.asarray(robot.states().q).tolist())
                            robot.SetNullSpaceObjectives(0.,0.,1.)
                            runner.robot_sample=guard
                            runner.execute(robot,start,stop,'extended_initial_pull',baseline,config,port,log)
                            final=guard(robot,mode)
                        jaw=held(port)
                        distance=float((start[:3]-final['tcp_pose_m_wxyz'][:3])@f)*1000.
                        if abs(distance-TARGET_MM)>1.5 or vision_change is None or abs(vision_change-TARGET_MM)>12.:
                            raise RuntimeError(f'Extended pull end unverified: TCP {distance:.2f} mm, vision {vision_change}')
                        result=dict(status='held_after_extended_pull',distance_mm=distance,
                                    visually_estimated_relative_displacement_mm=vision_change,
                                    robot_tcp=final['tcp_pose_m_wxyz'].tolist(),q_rad=list(robot.states().q),
                                    jaw=jaw,peak_axis_force_n=float(peak[0]),peak_force_change_n=float(peak[1]),
                                    peak_axis_torque_nm=float(peak[2]),peak_torque_change_nm=float(peak[3]),
                                    wrist_motion_command_count=1,release_command_count=0)
                        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                    except BaseException:
                        final=robot_sample(robot,Mode.IDLE)
                        log('held_at_stop',distance_mm=float((start[:3]-final['tcp_pose_m_wxyz'][:3])@f)*1000.,
                            wrist_tcp=final['tcp_pose_m_wxyz'].tolist(),jaw=held(port,reconnect_idle=True))
                        if images.frame is not None:
                            cv2.imwrite(str(out/'at_stop.png'),images.frame['rgb_image'])
                        raise
                save_snapshot(camera,out,robot=arm)
                log('finished',**result)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


def pull_80(arm,held_run,prep_run):
    global HELD,START_CONTEXT
    HELD=held_run
    START_CONTEXT=prep_run
    report=preflight(arm,read(LIMITS))
    print('CHECKED_80',report['planned_distance_mm'],report['margins'],flush=True)
    execute(arm,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('held',type=Path)
    parser.add_argument('preparation',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    pull_80(arm,args.held,args.preparation)
