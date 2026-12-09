"""Resume the held battery pull after the operator verifies no relative slip."""
from collections import deque
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import argparse
import json
import signal
import time

import cv2
import numpy as np
from flexivrdk import Mode,Model
from scipy.spatial import cKDTree

from air3s_modelbased_bilateral_repeat_20261208 import CameraStream,grayscale
from air3s_new_station_align_20261208 import ARCHIVE,LIMITS,RESOURCE,read
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_exposed_battery_side_photo_20261208 import margins_at
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_regrasp_right_oblique_20261208 import HD,SERIAL,sample_path,verify_camera
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from policy.deployment.hand_eye import from_wxyz,inverse
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,ready_gripper
from teaching.probe_robotiq_2f_status import read_status_registers,serial_port
from teaching.record import new_directory

HOLD=Path('/tmp/air3s-finish-extraction-midpoint-20261208/20261208T085858.908134Z')
PREVIOUS=Path('/tmp/air3s-reset80-finish-extraction-20261208/20261208T085817.833449Z')
PROFILE=(640,480,30)
INITIAL=ARCHIVE/'20261208T064441.132285Z'
SCENE=Path('/tmp/air3s-reset80-current-clearance-20261208/current_cloud.npy')
OUT=Path('/tmp/air3s-reset80-resume-finish-extraction-20261208')
PROOF_MM=4.5
STOP_MM=45.


class GripVision:
    """Track battery markings against its own wrist-camera reference."""

    def __init__(self,gray):
        self.reference=gray
        mask=np.zeros_like(gray)
        mask[328:353,318:366]=255
        self.initial=cv2.goodFeaturesToTrack(gray,26,.015,4,mask=mask,blockSize=5)
        if self.initial is None or len(self.initial)<8:
            raise RuntimeError('Too few visible battery markings for slip monitoring')
        self.history=deque(maxlen=3)

    def depth(self,frame):
        current=grayscale(frame)
        options=dict(winSize=(23,23),maxLevel=2)
        mapped,ok,_=cv2.calcOpticalFlowPyrLK(self.reference,current,self.initial,None,**options)
        if mapped is None:
            return None
        reverse,good,_=cv2.calcOpticalFlowPyrLK(current,self.reference,mapped,None,**options)
        if reverse is None:
            return None
        valid=(ok[:,0]>0)&(good[:,0]>0)&(np.linalg.norm(reverse[:,0]-self.initial[:,0],axis=1)<.75)
        if np.sum(valid)<max(8,len(valid)//2):
            return None
        A=self.initial[valid,0]
        B=mapped[valid,0]
        shift=B-A
        matrix,inliers=cv2.estimateAffinePartial2D(A,B,method=cv2.RANSAC,ransacReprojThreshold=1.15)
        if matrix is None or np.count_nonzero(inliers)<max(7,len(A)//2):
            return None
        scale=float(np.hypot(matrix[0,0],matrix[1,0]))
        angle=float(np.rad2deg(np.arctan2(matrix[1,0],matrix[0,0])))
        median=np.median(shift[np.asarray(inliers).ravel()>0],axis=0)
        self.history.append([float(median[0]),float(median[1]),scale,angle])
        return np.median(self.history,axis=0)


def held(fd, *, reconnect_idle=False):
    end=time.monotonic()+(.8 if reconnect_idle else 0.)
    while True:
        state=read_status_registers(fd,9)
        if (ready_gripper(state) and state['gOBJ']==2 and state['requested_position_raw']==108
                and 101<=state['position_raw']<=106):
            return state
        if state['gFLT']!='0x09' or time.monotonic()>=end:
            raise RuntimeError(f'Jaw no longer agrees with the accepted body grip: {state}')
        time.sleep(.03)


def make_plan(arm):
    robot=arm.robot
    last_frame=json.loads((HOLD/'camera.jsonl').read_text().splitlines()[-1])
    ref={'tcp':last_frame['tcp_pose_m_wxyz']}
    metadata=read(HOLD/'manifest.json')['devices']['robot']
    now=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
    q0=np.asarray(robot.states().q)
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or arm.metadata['tool_readback']!=metadata['tool_readback']
            or not within(now,np.asarray(ref['tcp']),.00065,.007)):
        raise RuntimeError('The current robot or tool no longer matches the inspected body grip')
    f=np.asarray(read(INITIAL/'plan.json')['guide']['guide_forward_world'])
    f=f/np.linalg.norm(f)
    geometry,links=load_geometry(RESOURCE)
    offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias=from_wxyz(now)@inverse(forward(q0,geometry)[-1]@offset)
    if np.linalg.norm(bias[:3,3])>.008:
        raise RuntimeError('Robot/tool geometry disagrees with the live pose')
    observed=np.load(SCENE)
    guide_scene=read(ARCHIVE/'20261208T072805.417877Z/lower_flank_review.json')['geometry']
    tail=np.asarray(guide_scene['rear_center_mm'])*.001
    body_frame=np.asarray(guide_scene['current_frame'])[:3,:3]
    body=(observed-tail)@body_frame
    # Filter the part that is intentionally gripped and travels with the tool.
    battery=np.all((body>=[-.027,-.032,-.002])&(body<=[.027,.025,.119]),axis=1)
    fixed=observed[~battery]
    all_tree=cKDTree(observed)
    fixed_tree=cKDTree(fixed)
    robot_model=Model(robot)
    qlim=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    boxes=np.concatenate((OPEN[:3],CLOSED))
    goals=[]
    a=now
    q=q0
    start_gaps=None
    original=read(PREVIOUS/'plan.json')
    already=float((np.asarray(original['start'][:3])-now[:3])@f)*1000.
    remaining=STOP_MM-already
    if not 22.<remaining<28.:
        raise RuntimeError('Current stop no longer matches the operator-checked partial pull')
    for mm in (remaining,):
        target=now.copy()
        target[:3]-=mm*.001*f
        low=np.full(4,np.inf)
        condition=0.
        for i,s in enumerate(sample_path(a,target)):
            if i:
                ok,sol=robot_model.reachable(s.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(sol)-q))>np.deg2rad(3.):
                    raise RuntimeError('No continuous joint solution along the guide')
                q=np.asarray(sol)
            tf=from_wxyz(s)
            gap=margins_at(q,geometry,links,offset,bias,boxes,all_tree,qlim)
            palm=min(point_distance(fixed_tree,tf,*box)*1000 for box in OPEN[:3])
            jaw=min(point_distance(fixed_tree,tf,*box)*1000 for box in CLOSED)
            sigma,cond=jacobian_metrics(q,geometry)
            if start_gaps is None:
                start_gaps=[palm,jaw]
            # Grip is already accepted. The coarse closing envelopes may cover
            # part of the guides at this pose. The retreat must leave that
            # region without further palm intrusion or loss of link clearance.
            if gap[1]<20. or gap[2]<5. or sigma<.083 or cond>13.5 or palm<min(4.,start_gaps[0]-.4):
                raise RuntimeError(f'Unsupported held retreat at {s[:3]}: {gap}, palm {palm}, Jacobian {cond}')
            low=np.minimum(low,[palm,jaw,gap[1],gap[2]])
            condition=max(condition,cond)
        goals.append(dict(goal=target.tolist(),target_mm=mm,minimum_model_margins=low.tolist(),
                         maximum_condition=condition))
        a=target
    battery_axis=np.asarray(guide_scene['guide_forward_unit'])
    axis=from_wxyz(now)[:3,2]
    def attitude(v):
        return [float(np.rad2deg(np.arctan2(v[2],np.linalg.norm(v[:2])))),
                float(np.rad2deg(np.arctan2(v[1],v[0])))]
    initial=read(INITIAL/'result.json')
    plan=dict(start=now.tolist(),q0=q0.tolist(),goals=goals,guide_forward_world=f.tolist(),
              tool_pitch_and_heading_deg=attitude(axis),battery_pitch_and_heading_deg=attitude(battery_axis),
              grip_reference=str(HOLD),limits=read(LIMITS),
              measured_full_guide_travel_mm=114.,initial_relative_withdrawal_mm=initial['visually_estimated_relative_displacement_mm'],
              visible_body_tail_world_mm=(tail*1000).tolist(),held_orientation=True,previous_withdrawal_mm=already,operator_confirmed_no_slip=True)
    return plan,geometry,qlim


def execute(arm,plan,geometry,qlim,out):
    robot=arm.robot
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.03,max_linear_m_s2=.010,
                     max_force_change_n=plan['limits']['force_change_stop_n'],
                     contact_wrench_limit_n_nm=[plan['limits']['absolute_axis_force_stop_n']]*3+
                                              [plan['limits']['absolute_axis_torque_stop_nm']]*3)
    runner.GATE_POSITION=.00055
    runner.GATE_ANGLE=.006
    runner.guard_jaws=held
    anchor=np.asarray(plan['start'])
    axis=np.asarray(plan['guide_forward_world'])
    gray=cv2.imread(str(HOLD/'rgb/002.png'),cv2.IMREAD_GRAYSCALE)
    for flag in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(flag,runner.interrupted)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**data):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data,flush=True)

        with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
            if camera.metadata['serial']!=SERIAL:
                raise RuntimeError('Wrong wrist camera')
            match=verify_camera(HOLD/'rgb/002.png',camera,out)
            if not match:
                raise RuntimeError('Initial held scene was not confirmed with fresh data')
            valid_jaw=held(port,reconnect_idle=True)
            baseline=runner.baseline(robot,Mode.IDLE,anchor,port)
            log('held_preflight',jaw=valid_jaw,image_agreement=match,wrench=baseline.tolist())
            thresholds=np.array([plan['limits'][x] for x in ('absolute_axis_force_stop_n','force_change_stop_n',
                                      'absolute_axis_torque_stop_nm','torque_change_stop_nm')])
            peak=np.zeros(4)
            largest_visual=0.
            snapshots=[]
            try:
                for segment in plan['goals']:
                    vision=GripVision(gray)
                    with CameraStream(camera,vision) as images:
                        images.track=True
                        deadline=time.monotonic()+3.
                        while images.measure is None and time.monotonic()<deadline:
                            time.sleep(.02)
                        images.healthy()
                        if images.measure is None:
                            raise RuntimeError('Could not establish the held battery image reference')
                        measure0=images.measure[1]

                        def guard(device,mode):
                            nonlocal largest_visual
                            info=robot_sample(device,mode)
                            wrench=info['wrench']
                            delta=wrench-baseline
                            values=[max(abs(wrench[:3])),np.linalg.norm(delta[:3]),
                                    max(abs(wrench[3:])),np.linalg.norm(delta[3:])]
                            np.maximum(peak,values,out=peak)
                            if np.any(values>=thresholds):
                                raise RuntimeError('Configured force or torque protection reached')
                            q=np.asarray(device.states().q)
                            sigma,cond=jacobian_metrics(q,geometry)
                            rel=info['tcp_pose_m_wxyz'][:3]-anchor[:3]
                            transverse=np.linalg.norm(rel-(rel@axis)*axis)
                            if (min(np.minimum(q-qlim[0],qlim[1]-q))<np.deg2rad(4.7)
                                    or sigma<.079 or cond>14. or transverse>.00085):
                                raise RuntimeError('Robot left the planned straight guide withdrawal')
                            images.healthy()
                            data=images.measure
                            if data is None or time.monotonic_ns()-data[0]>750_000_000:
                                raise RuntimeError('Fresh battery markings no longer tracked')
                            reading=data[1]
                            movement=float(np.linalg.norm(reading[:2]-measure0[:2]))
                            largest_visual=max(largest_visual,movement)
                            if (movement>4.5 or abs(reading[2]-measure0[2])>.045
                                    or abs(reading[3]-measure0[3])>2.7):
                                log('slip_stop',held_pattern_change=reading.tolist(),phase=segment['target_mm'])
                                raise RuntimeError('Battery moved relative to the wrist camera during the held pull')
                            return info

                        start=guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                        held(port,reconnect_idle=True)
                        runner.robot_sample=guard
                        runner.LINEAR_SPEED=.0016 if segment['target_mm']==PROOF_MM else .0026
                        with motion_mode(robot,Mode,True,controls,log) as mode:
                            robot.SetNullSpacePosture(list(robot.states().q))
                            robot.SetNullSpaceObjectives(0.,0.,1.)
                            runner.execute(robot,start,np.asarray(segment['goal']),
                                           f'held_pull_to_{segment["target_mm"]:.1f}_mm',baseline,controls,port,log)
                        final=guard(robot,Mode.IDLE)
                        settled=held(port,reconnect_idle=True)
                        distance=float((anchor[:3]-final['tcp_pose_m_wxyz'][:3])@axis)*1000.
                        optical=images.measure[1].tolist()
                        log('stage_verified',tcp_travel_mm=distance, held_jaw=settled,
                            battery_pattern=optical, target_mm=segment['target_mm'])
                    folder=out/('proof' if segment['target_mm']==PROOF_MM else 'final')
                    folder.mkdir()
                    save_snapshot(camera,folder,robot=arm,timeout_s=12)
                    snapshots.append(str(folder))
                status=dict(stopped=robot.stopped(),mode=robot.mode().name,tcp=final['tcp_pose_m_wxyz'].tolist(),
                            jaw=settled,tcp_withdrawal_mm=distance,combined_tcp_withdrawal_mm=distance+plan['previous_withdrawal_mm'],
                            peak_guard_values=peak.tolist(),max_battery_image_shift_px=largest_visual,
                            commands_release=0,final_geometry_verification_pending=True)
                (out/'result.json').write_text(json.dumps(status,indent=2)+'\n')
                log('withdrawal_stopped',**status)
            except BaseException as exc:
                snapshot=dict(detail=str(exc))
                if robot.mode()==Mode.IDLE and robot.stopped():
                    snapshot['tcp']=list(robot.states().tcp_pose)
                    snapshot['jaw']=read_status_registers(port,9)
                log('aborted',**snapshot)
                raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    opts=parser.parse_args()
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,geometry,qlim=make_plan(arm)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('CHECKED_PLAN',plan,flush=True)
    if opts.execute:
        execute(arm,plan,geometry,qlim,out)
