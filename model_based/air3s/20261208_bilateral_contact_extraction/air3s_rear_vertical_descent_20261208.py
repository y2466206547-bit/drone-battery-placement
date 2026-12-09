"""One open-jaw vertical return to the recorded Air 3S rear observation height."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import signal
import time

from flexivrdk import Mode, Model
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_exposed_battery_side_photo_20261208 import scene, margins_at
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE, LIMITS, read
from air3s_opposite_latch_clearance import point_distance
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_observation_20261208 import HAND, LEFT, SUPPORT
from air3s_regrasp_right_oblique_20261208 import (
    HD, PROFILE, SERIAL, repeated_photo_cloud, sample_path, verify_camera,
)
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from policy.deployment.hand_eye import from_wxyz
from policy.deployment.live_approach import motion_mode, robot_sample
from policy.deployment.pick_place import TaskConfig, within
from teaching.camera_snapshot import check_camera, save_snapshot
from teaching.devices import Flexiv, Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

HIGH=ARCHIVE/'20261208T060620.354483Z'
LOW=ARCHIVE/'20261208T055051.452333Z'
RIGHT=ARCHIVE/'20261208T055929.527213Z/right'
OUT=Path('/tmp/air3s-rear-vertical-descent-20261208')
MIN_TOOL_GAP_MM=6.
MAX_ROUTE_OFFSET_M=.0012
MAX_ANGLE_ERROR_RAD=.008


def make_check(arm):
    r=arm.robot
    start=robot_sample(r,Mode.IDLE)['tcp_pose_m_wxyz']
    actual_q=np.asarray(r.states().q)
    high=read(HIGH/'result.json')
    support=read(SUPPORT/'device_readback.json')['robot_after']
    if (not r.stopped() or r.busy() or r.recovery()
            or arm.metadata['tool_readback']!=support['tool']
            or not within(start,np.array(high['tcp']),.0006,.007)
            or max(abs(actual_q-high['q']))>np.deg2rad(.25)):
        raise RuntimeError('The current stationary pose or active tool differs from the recorded high position')
    _,_,_,_,old,g,links,offset,bias,boxes=scene(
        arm,np.asarray(support['tcp_pose_m_wxyz']),np.asarray(support['q_rad']))

    def remove_pedestal(points):
        local=(points-bias[:3,3])@bias[:3,:3]
        mask=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
        return points[~mask]

    cloud=np.vstack((old.data,remove_pedestal(observe(LEFT,HAND)),
                     remove_pedestal(observe(HIGH/'rear_return',HAND)),
                     remove_pedestal(repeated_photo_cloud(RIGHT))))
    tree=cKDTree(cloud)
    qlimits=np.array(r.info().q_min),np.array(r.info().q_max)
    model=Model(r)
    goal=start.copy()
    goal[2]=read(LOW/'result.json')['tcp'][2]
    if not .065<start[2]-goal[2]<.078:
        raise RuntimeError('The planned vertical move is outside the expected short return')
    rows=[]
    q=actual_q.copy()

    def tool_gap(p):
        T=from_wxyz(p)
        return min(point_distance(tree,T,*box)*1000. for box in boxes)

    for i,p in enumerate(sample_path(start,goal)):
        if i:
            ok,qn=model.reachable(p.tolist(),q.tolist(),False)
            if not ok or max(abs(np.asarray(qn)-q))>np.deg2rad(3.8):
                raise RuntimeError('The vertical return IK left its checked continuous branch')
            q=np.asarray(qn)
        js=margins_at(q,g,links,offset,bias,boxes,tree,qlimits)
        sigma,condition=jacobian_metrics(q,g)
        gap=tool_gap(p)
        rows.append(dict(tcp=p.tolist(),q_rad=q.tolist(),tool_gap_mm=gap,arm_gap_mm=float(js[1]),
                         joint_margin_deg=float(js[2]),scaled_sigma=sigma,condition=condition))
        if min(gap,js[0])<MIN_TOOL_GAP_MM or js[1]<24. or js[2]<5.4 or sigma<.083 or condition>13.5:
            raise RuntimeError(f'Vertical return sample {i} fails the local clearance or geometry check: {gap:.2f} {js} {sigma:.4f}')
    plan=dict(start=start.tolist(),start_q=actual_q.tolist(),goal=goal.tolist(),path=rows,
              source_high_capture=str(HIGH/'rear_return'),source_oblique_capture=str(RIGHT),
              setup=arm.metadata['tool_readback'],settings=read(LIMITS),min_tool_gap_mm=MIN_TOOL_GAP_MM,
              validated_minimum_predicted_tool_gap_mm=min(r['tool_gap_mm'] for r in rows))
    return plan,tool_gap,qlimits,g


def run(arm,plan,tool_gap,qlimits,geometry,out):
    r=arm.robot
    settings=plan['settings']
    start=np.array(plan['start'])
    goal=np.array(plan['goal'])
    E=from_wxyz(start)[:3,:3]
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.GATE_POSITION=.0008
    runner.GATE_ANGLE=.007
    runner.LINEAR_SPEED=.004
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.035,max_linear_m_s2=.030,
                     max_force_change_n=settings['force_change_stop_n'],
                     contact_wrench_limit_n_nm=[settings['absolute_axis_force_stop_n']]*3+
                                                  [settings['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)

    check_camera()
    samples=[]
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**data):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data,flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port:
                reference=HIGH/'rear_return/rgb/002.png'
                verify=[]
                for profile in (PROFILE,HD):
                    with closing(Orbbec(profile[2],exact_rgb=profile,exact_depth=profile)) as camera:
                        if camera.metadata['serial']!=SERIAL:
                            raise RuntimeError('Unexpected camera')
                        verify=verify_camera(reference,camera,out)
                    if verify:
                        break
                if not verify:
                    raise RuntimeError('Live image did not arrive on either profile')
                old=robot_sample(r,Mode.IDLE)['tcp_pose_m_wxyz']
                if not within(old,start,.0006,.007) or max(abs(np.asarray(r.states().q)-plan['start_q']))>np.deg2rad(.25):
                    raise RuntimeError('The robot changed position after the vertical route was checked')
                base=runner.baseline(r,Mode.IDLE,start,port)
                log('preflight',scene_agreement=verify,baseline_wrench=base.tolist(),open_jaw=open_status(port))
                def guard(device,mode):
                    sample=robot_sample(device,mode)
                    p=sample['tcp_pose_m_wxyz']
                    q=np.asarray(device.states().q)
                    wrench=sample['wrench']
                    delta=wrench-base
                    values=(np.max(abs(wrench[:3])),np.linalg.norm(delta[:3]),
                            np.max(abs(wrench[3:])),np.linalg.norm(delta[3:]))
                    caps=[settings[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                                'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    gap=tool_gap(p)
                    sigma,cond=jacobian_metrics(q,geometry)
                    lateral=float(np.linalg.norm(p[:2]-start[:2]))
                    angle=Rotation.from_matrix(E.T@from_wxyz(p)[:3,:3]).magnitude()
                    samples.append((gap,lateral,cond,*map(float,values)))
                    if any(a>=b for a,b in zip(values,caps)):
                        log('wrench_stop',wrench_world=wrench.tolist())
                        raise RuntimeError('Configured force or torque protection reached')
                    if (lateral>MAX_ROUTE_OFFSET_M or angle>MAX_ANGLE_ERROR_RAD or gap<MIN_TOOL_GAP_MM
                            or p[2]<goal[2]-.0012 or p[2]>start[2]+.0012):
                        log('path_stop',tcp=p.tolist(),tool_gap_mm=gap,lateral_error_m=lateral,angle_rad=angle)
                        raise RuntimeError('Measured path or clearance moved outside the verified vertical corridor')
                    if np.min(np.minimum(q-qlimits[0],qlimits[1]-q))<np.deg2rad(4.8) or sigma<.083 or cond>13.5:
                        raise RuntimeError('Live joint configuration left the checked operating region')
                    return sample
                runner.robot_sample=guard
                with motion_mode(r,Mode,True,controls,log) as mode:
                    guard(r,mode)
                    r.SetNullSpacePosture(list(r.states().q))
                    r.SetNullSpaceObjectives(0.,0.,1.)
                    runner.execute(r,start,goal,'vertical_descent_to_rear_observation',base,controls,port,log)
                final=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
                jaw=open_status(port,startup=True)
                if not r.stopped() or not within(final,goal,.001,.008):
                    raise RuntimeError('The final low observation pose was not confirmed')
                data=np.asarray(samples)
                result=dict(tcp=final.tolist(),q=list(r.states().q),mode=r.mode().name,stopped=r.stopped(),
                            jaw=jaw,vertical_descent_mm=float((start[2]-final[2])*1000.),
                            max_horizontal_error_mm=float(data[:,1].max()*1000.),
                            min_modeled_tool_gap_mm=float(data[:,0].min()),max_condition=float(data[:,2].max()),
                            peak_guard_values=np.max(data[:,3:],axis=0).tolist(),wrench=list(r.states().ext_wrench_in_world))
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                log('returned',**result)
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Unexpected camera')
                    end=out/'rear_low'
                    end.mkdir()
                    save_snapshot(camera,end,robot=arm,timeout_s=12)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,gap,qlimits,geometry=make_check(arm)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('VERTICAL_PLAN',plan['goal'],plan['validated_minimum_predicted_tool_gap_mm'],flush=True)
    run(arm,plan,gap,qlimits,geometry,out)
