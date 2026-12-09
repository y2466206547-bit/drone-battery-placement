"""Return from the inspected left view to an open, rear observation pose."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_reset80_left_photo_20261208 import SUPPORT,ARCHIVE,HD,margins_at,scene,samples
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_right_oblique_20261208 import repeated_photo_cloud
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import read,agreement
from air3s_regrasp_observation_20261208 import GUIDE,HAND
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

OUT=Path('/tmp/air3s-reset80-return-from-left-20261208')
LEFT=ARCHIVE/'20261208T071623.130418Z'
SERIAL='CV28460000FJ'


def make_plan(arm):
    robot=arm.robot
    prior=read(LEFT/'plan.json')
    reference=read(LEFT/'result.json')
    support=read(SUPPORT/'device_readback.json')['robot_after']
    sample=robot_sample(robot,Mode.IDLE)
    start=sample['tcp_pose_m_wxyz']
    q0=np.asarray(robot.states().q)
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or arm.metadata['tool_readback']!=support['tool']
            or not within(start,np.array(reference['robot_tcp']),.0006,.007)
            or np.max(abs(q0-reference['q_rad']))>np.deg2rad(.22)):
        raise RuntimeError('Current arm and tool differ from the recorded left viewing pose')
    _,_,_,tail,tree,geom,bounds,offset,bias,boxes=scene(
        arm,np.asarray(support['tcp_pose_m_wxyz']),np.asarray(support['q_rad']))
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    view=repeated_photo_cloud(LEFT)
    local=(view-bias[:3,3])@bias[:3,:3]
    pedestal=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
    tree=cKDTree(np.vstack((tree.data,view[~pedestal])))
    def inspect(q):
        return margins_at(q,geom,bounds,offset,bias,boxes,tree,qlimits)
    high=np.asarray(prior['staging']['points'][-1]['goal'])
    high_q=np.asarray(prior['staging']['last_q'])
    joints=[(1-u)*q0+u*high_q for u in np.linspace(0.,1.,max(48,int(np.ceil(max(abs(q0-high_q))/.018))+1))]
    joint_min=np.min([inspect(q) for q in joints],axis=0)
    conditioning=np.array([jacobian_metrics(q,geom) for q in joints])
    if np.any(joint_min<[22.,24.,5.2]) or conditioning[:,0].min()<.083 or conditioning[:,1].max()>13.2:
        raise RuntimeError(f'Reverse high joint sweep does not pass: {joint_min}, {conditioning.min(axis=0)}')
    model=Model(robot)
    clear=np.asarray(prior['staging']['points'][0]['goal'])
    targets=[]
    for shift in (.003,0.,-.008):
        candidate=clear.copy()
        candidate[:3]+=shift*GUIDE
        targets.append(candidate)
    accepted=None
    failed=[]
    for candidate in targets:
        q=high_q.copy()
        minima=np.full(3,np.inf)
        for n,p in enumerate(samples(high,candidate)):
            yes,qnext=model.reachable(p.tolist(),q.tolist(),False)
            if not yes:
                failed.append(('IK',n))
                break
            qnext=np.asarray(qnext)
            m=inspect(qnext)
            sigma,condition=jacobian_metrics(qnext,geom)
            if np.any(m<[20.,24.,5.2]) or sigma<.083 or condition>13.2 or np.max(abs(qnext-q))>np.deg2rad(4.):
                failed.append(('clearance',n,m.tolist()))
                break
            minima=np.minimum(minima,m)
            q=qnext
        else:
            accepted=dict(pose=candidate.tolist(),q=q.tolist(),minimum_margins=minima.tolist())
            break
    return dict(side_start=start.tolist(),side_start_q=q0.tolist(),rear_high_pose=high.tolist(),
                rear_high_q=high_q.tolist(),reverse_minimum_margins=joint_min.tolist(),
                reverse_maximum_condition=float(conditioning[:,1].max()),rear_view=accepted,
                rejected_rear_routes=failed,settings=prior['configuration'],reference=str(LEFT))


def measured_side_match(camera):
    template=cv2.imread(str(LEFT/'rgb/002.png'),cv2.IMREAD_GRAYSCALE)
    # Fixed guide detail and front section of the supported battery are both in this patch.
    return agreement(camera,LEFT/'rgb/002.png',(470,376,148,178))


def execute(arm,plan,out):
    robot=arm.robot
    limits=plan['settings']
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    geom=scene(arm,np.array(read(SUPPORT/'device_readback.json')['robot_after']['tcp_pose_m_wxyz']),
               np.array(read(SUPPORT/'device_readback.json')['robot_after']['q_rad']))[5]
    start=np.array(plan['side_start'])
    q0=np.array(plan['side_start_q'])
    end=np.array(plan['rear_high_q'])
    if (not within(robot.states().tcp_pose,start,.0006,.007)
            or np.max(abs(np.asarray(robot.states().q)-q0))>np.deg2rad(.22)):
        raise RuntimeError('Robot moved after preflight')
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.00105
    runner.GATE_ANGLE=.015
    config=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.1,
                   max_force_change_n=limits['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                              [limits['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**fields),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,fields,flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port:
                with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong camera')
                    scores=measured_side_match(camera)
                baseline=runner.baseline(robot,Mode.IDLE,start,port)
                log('preflight',wrench_world=baseline.tolist(),gripper=open_status(port),still_supported_scores=scores)
                def guard(device,mode):
                    data=robot_sample(device,mode)
                    w=data['wrench']
                    d=w-baseline
                    v=(max(abs(w[:3])),np.linalg.norm(d[:3]),max(abs(w[3:])),np.linalg.norm(d[3:]))
                    caps=[limits[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                              'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    q=np.asarray(device.states().q)
                    if any(a>=b for a,b in zip(v,caps)):
                        raise RuntimeError(f'Configured wrench threshold reached: {np.round(v,3)}')
                    sigma,condition=jacobian_metrics(q,geom)
                    if (np.min(np.minimum(q-qlimits[0],qlimits[1]-q))<np.deg2rad(4.6)
                            or sigma<.083 or condition>13.2):
                        raise RuntimeError('Joint margin or conditioning below the checked range')
                    return data
                runner.robot_sample=guard
                delta=end-q0
                duration=max(4.,float(np.max(abs(delta))/.047))
                speed=np.maximum(abs(delta)/duration,.00025)
                try:
                    robot.SwitchMode(Mode.NRT_JOINT_POSITION)
                    guard(robot,Mode.NRT_JOINT_POSITION)
                    open_status(port)
                    robot.SendJointPosition(end.tolist(),[0.]*7,[0.]*7,speed.tolist(),np.maximum(speed*2.2,.001).tolist())
                    log('joint_return_started',minimum_margins=plan['reverse_minimum_margins'])
                    deadline=time.monotonic()+duration+8.
                    quiet=0
                    next_jaw=0.
                    while time.monotonic()<deadline:
                        now=time.monotonic()
                        s=guard(robot,Mode.NRT_JOINT_POSITION)
                        q=np.asarray(robot.states().q)
                        u=np.clip((q-q0)@delta/(delta@delta),0.,1.)
                        err=float(np.rad2deg(np.max(abs(q-q0-u*delta))))
                        log('feedback',tcp=s['tcp_pose_m_wxyz'].tolist(),wrench_world=s['wrench'].tolist(),
                            joint_line_error_deg=err)
                        if err>.6:
                            raise RuntimeError(f'Reverse joint sweep line error {err:.3f} deg')
                        if now>=next_jaw:
                            open_status(port)
                            next_jaw=now+.15
                        near=(max(abs(q-end))<np.deg2rad(.12) and np.linalg.norm(s['tcp_vel'][:3])<.001
                              and np.linalg.norm(s['tcp_vel'][3:])<.015 and
                              within(s['tcp_pose_m_wxyz'],np.array(plan['rear_high_pose']),.0014,.017))
                        quiet=quiet+1 if near else 0
                        if quiet>=6:
                            break
                        time.sleep(.025)
                    else:
                        raise TimeoutError('High rear pose did not settle')
                finally:
                    robot.Stop()
                    until=time.monotonic()+2.
                    while robot.connected() and (not robot.stopped() or robot.mode()!=Mode.IDLE) and time.monotonic()<until:
                        time.sleep(.025)
                    if not robot.connected() or not robot.stopped() or robot.mode()!=Mode.IDLE:
                        raise RuntimeError('Cannot confirm controller stationary IDLE')
                    log('stop_confirmed',tcp=list(robot.states().tcp_pose))
                if plan['rear_view']:
                    with motion_mode(robot,Mode,True,config,log) as mode:
                        target=np.asarray(plan['rear_view']['pose'])
                        actual=guard(robot,mode)['tcp_pose_m_wxyz']
                        robot.SetNullSpacePosture(list(robot.states().q))
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        runner.LINEAR_SPEED=.013
                        runner.execute(robot,actual,target,'open_rear_view',baseline,config,port,log)
                jaw=open_status(port,startup=True)
                robot_sample(robot,Mode.IDLE)
                if not robot.stopped():
                    raise RuntimeError('Robot was not stationary at capture pose')
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong camera')
                    save_snapshot(camera,out,robot=arm,timeout_s=12)
                result=dict(tcp=list(robot.states().tcp_pose),q=list(robot.states().q),wrench=list(
                    robot.states().ext_wrench_in_world),jaw=jaw,rear_view=plan['rear_view'] is not None)
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                log('finished',**result)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan=make_plan(arm)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('PLAN',json.dumps(plan),flush=True)
    execute(arm,plan,out)
