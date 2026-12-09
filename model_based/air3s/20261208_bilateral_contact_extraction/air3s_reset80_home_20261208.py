"""Return the reset workcell to the horizontal battery-alignment pose."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import cv2
from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import margins_at,scene
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,LIMITS,read
from air3s_prepare_for_guided_insertion_plan import observe,tool_parts
from air3s_regrasp_observation_20261208 import GUIDE,HAND,SUPPORT
from air3s_regrasp_right_oblique_20261208 import HD,PROFILE,SERIAL,sample_path
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,Robotiq,ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

CAP=Path('/tmp/air3s-reset80-scene-20261208/20261208T064130.008404Z')
PREP=ARCHIVE/'20261208T051810.483831Z'
OUT=Path('/tmp/air3s-reset80-home-20261208')


def plan(arm):
    r=arm.robot
    ref=read(CAP/'device_readback.json')['robot_after']
    previous=read(PREP/'device_readback.json')['robot_after']
    s=robot_sample(r,Mode.IDLE)
    start=s['tcp_pose_m_wxyz']
    q0=np.asarray(r.states().q)
    if (not r.stopped() or r.busy() or r.recovery() or arm.metadata['tool_readback']!=ref['tool']
            or not within(start,np.array(ref['tcp_pose_m_wxyz']),.00065,.008)
            or max(abs(q0-ref['q_rad']))>np.deg2rad(.25)):
        raise RuntimeError('The robot or tool changed since the reset scene snapshot')
    setup=read(SUPPORT/'device_readback.json')['robot_after']
    _,_,_,_,_,g,links,offset,bias,boxes=scene(arm,np.array(setup['tcp_pose_m_wxyz']),np.array(setup['q_rad']))
    last=observe(CAP,HAND)
    stable=observe(PREP,HAND)
    local=(last-bias[:3,3])@bias[:3,:3]
    base=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
    cloud=np.vstack((stable,last[~base]))
    tree=cKDTree(cloud)
    qlim=np.asarray(r.info().q_min),np.asarray(r.info().q_max)
    model=Model(r)
    goal=np.asarray(previous['tcp_pose_m_wxyz'])
    def check(a,b,q):
        minima=np.full(3,np.inf)
        largest=0.
        for i,p in enumerate(sample_path(np.asarray(a),np.asarray(b))):
            if i:
                ok,v=model.reachable(p.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(v)-q))>np.deg2rad(4.):
                    return None,('ik',i)
                q=np.asarray(v)
            m=margins_at(q,g,links,offset,bias,OPEN,tree,qlim)
            sigma,cond=jacobian_metrics(q,g)
            if np.any(m<[6.,23.,5.3]) or sigma<.083 or cond>13.2:
                return None,('clearance',i,np.round(m,2).tolist(),sigma,cond)
            minima=np.minimum(minima,m)
            largest=max(largest,cond)
        return dict(goal=b.tolist(),q=q.tolist(),min_clearances=minima.tolist(),max_condition=largest),None
    options=[[goal]]
    for setback,up in ((.030,.0),(.043,0.),(.046,.014),(.054,.020)):
        clear=start.copy();clear[:3]-=setback*GUIDE
        higher=clear.copy();higher[2]+=up
        options.append([clear,higher,goal] if up else [clear,goal])
    failures=[]
    for waypoints in options:
        route=[]
        a=start
        q=q0
        for b in waypoints:
            ok,reason=check(a,b,q)
            if not ok:
                failures.append(reason)
                break
            route.append(ok)
            a,q=b,np.asarray(ok['q'])
        else:
            report=dict(start=start.tolist(),start_q=q0.tolist(),route=route,failures=failures,
                        input_scene=str(CAP),settings=read(LIMITS))
            return report,check,g,qlim
    raise RuntimeError(f'No checked route back to the preparation pose: {failures}')


def same_reset_view(camera):
    sample=cv2.imread(str(CAP/'rgb/002.png'),0)
    roi=np.s_[277:452,266:409]
    expected=sample[roi]
    seen=[]
    warm=time.monotonic()+1.25
    deadline=warm+5.
    while time.monotonic()<deadline:
        frame=camera.read()
        if frame is None or time.monotonic()<warm:
            continue
        gray=cv2.cvtColor(frame['rgb_image'],cv2.COLOR_BGR2GRAY)
        seen.append(float(cv2.matchTemplate(gray[roi],expected,cv2.TM_CCOEFF_NORMED)[0,0]))
        if len(seen)>=3 and min(seen[-3:])>=.93:
            return seen[-3:]
    raise RuntimeError(f'Current seated battery or fixture no longer agrees with the snapshot: {seen[-3:]}')


def act(arm,p,check,geom,qlim,out):
    robot=arm.robot
    limits=p['settings']
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.GATE_POSITION=.00065
    runner.GATE_ANGLE=.009
    runner.LINEAR_SPEED=.007
    runner.guard_jaws=lambda fd,reconnect_idle=False:open_status(fd,startup=reconnect_idle)
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.065,
                     max_force_change_n=limits['force_change_stop_n'],
                     contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                                 [limits['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**args):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**args),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,args,flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                if camera.metadata['serial']!=SERIAL:
                    raise RuntimeError('Unexpected wrist camera')
                score=same_reset_view(camera)
                curr=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                if not within(curr,np.asarray(p['start']),.0005,.007) or not robot.stopped():
                    raise RuntimeError('Arm moved during seated battery scene confirmation')
                jaw=Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',gripper_speed=0,
                                gripper_force=0,open_position=0,close_position=124))
                for _ in range(10):
                    before=jaw.read()
                    if ready_gripper(before):
                        break
                    if before['gFLT']!='0x09':
                        raise RuntimeError(f'Unexpected jaw fault {before}')
                    time.sleep(.04)
                else:
                    raise RuntimeError('Unable to establish healthy jaw communication')
                if before['position_raw']>4 or before['requested_position_raw']>0:
                    jaw.command('open',0,deadline_ns=time.monotonic_ns()+500_000_000)
                    log('reset_open_sent',previous=before)
                    deadline=time.monotonic()+4.
                    while time.monotonic()<deadline:
                        current=jaw.read()
                        if not ready_gripper(current):
                            raise RuntimeError('A fault occurred while opening the jaw')
                        if current['position_raw']<=4 and current['requested_position_raw']==0 and current['gOBJ']==3:
                            break
                        time.sleep(.032)
                    else:
                        raise TimeoutError('The jaw did not become fully open')
                base=runner.baseline(robot,Mode.IDLE,curr,port)
                log('preflight',scene_agreement=score,wrench_world=base.tolist(),opening=open_status(port))
                def guard(device,mode):
                    s=robot_sample(device,mode)
                    w=s['wrench']
                    delta=w-base
                    values=(np.max(abs(w[:3])),np.linalg.norm(delta[:3]),np.max(abs(w[3:])),np.linalg.norm(delta[3:]))
                    thresh=[limits[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                                'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    q=np.array(device.states().q)
                    sigma,cond=jacobian_metrics(q,geom)
                    if any(a>=b for a,b in zip(values,thresh)):
                        raise RuntimeError('Configured force or torque protection reached')
                    if min(np.minimum(q-qlim[0],qlim[1]-q))<np.deg2rad(4.8) or sigma<.083 or cond>13.2:
                        raise RuntimeError('Robot left the checked joint region')
                    return s
                runner.robot_sample=guard
                for i,leg in enumerate(p['route'],1):
                    curr=guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                    q=np.array(robot.states().q)
                    end=np.array(leg['goal'])
                    actual,why=check(curr,end,q)
                    if not actual:
                        raise RuntimeError(f'Actual reset return route differs: {why}')
                    open_status(port,startup=True)
                    with motion_mode(robot,Mode,True,controls,log) as mode:
                        guard(robot,mode)
                        robot.SetNullSpacePosture(q.tolist())
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        runner.execute(robot,curr,end,f'home_for_bilateral_unlock_{i}',base,controls,port,log)
                open_state=open_status(port,startup=True)
                status=arm.read()
                status['tool']=arm.metadata['tool_readback']
                data=dict(robot_after=status,camera_serial=SERIAL,gripper=open_state,
                          stopped=robot.stopped(),wrench=list(robot.states().ext_wrench_in_world))
                (out/'device_readback.json').write_text(json.dumps(data,indent=2)+'\n')
                save_snapshot(camera,out,robot=arm,timeout_s=12)
                log('returned',**data)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    a=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    p,check,g,limits=plan(a)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    (out/'plan.json').write_text(json.dumps(p,indent=2)+'\n')
    act(a,p,check,g,limits,out)
