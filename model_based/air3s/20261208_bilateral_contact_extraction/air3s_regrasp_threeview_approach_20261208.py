"""Plan and execute an open-jaw, three-view Air 3S broad-pad approach."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
from itertools import product
import json
from pathlib import Path
import signal
import time

from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import margins_at,scene
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,LIMITS,read
from air3s_opposite_latch_clearance import point_distance
from air3s_regrasp_observation_20261208 import SUPPORT
from air3s_regrasp_right_oblique_20261208 import HD,PROFILE,SERIAL,sample_path,verify_camera
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_threeview_geometry_20261208 import (
    BOXES,PALM,REAR,OUT as GEOMETRY,geometry,report_targets,
)
from air3s_regrasp_space_20261208 import pose as tool_transform
from air3s_bilateral_latch_photo_20261208 import pose
from policy.deployment.hand_eye import from_wxyz
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

OUT=Path('/tmp/air3s-regrasp-threeview-approach-20261208')
OPEN_MARGIN=3.2
PALM_MARGIN=5.5
FIXTURE_MARGIN=5.
OPEN_BOXES=BOXES.copy()
# The forward probe reads 34.4–55.6 mm to the visible open tips and pads.
# 33 mm includes the spread across the sampled open-jaw poses.
OPEN_BOXES[3:,:,0]=np.sign(OPEN_BOXES[3:,:,0])*np.maximum(np.abs(OPEN_BOXES[3:,:,0]),.033)


def clearances(T,points,boxes):
    local=(points-T[:3,3])@T[:3,:3]
    results=[]
    for lo,hi in boxes:
        delta=np.maximum(np.maximum(lo-local,local-hi),0.)
        results.append(float(np.sqrt(np.min(np.sum(delta*delta,axis=1)))*1000.))
    return np.array(results)


def closing_clearance(T,fixtures):
    """Bound fingers moving toward the shell, including distal travel with closure."""
    gap=np.inf
    for shift in np.linspace(0.,.023,6):
        boxes=OPEN_BOXES[3:].copy()
        boxes[:3,:,0]-=shift
        boxes[3:,:,0]+=shift
        boxes[:,1,2]+=.006*(shift/.023)
        gap=min(gap,*clearances(T,fixtures,boxes))
    return float(gap)


def make_plan(arm):
    r=arm.robot
    ref=read(REAR/'result.json')
    data=robot_sample(r,Mode.IDLE)
    start=data['tcp_pose_m_wxyz']
    q0=np.asarray(r.states().q)
    support=read(SUPPORT/'device_readback.json')['robot_after']
    if (not r.stopped() or r.busy() or r.recovery()
            or arm.metadata['tool_readback']!=support['tool']
            or not within(start,np.array(ref['tcp']),.0006,.007)
            or max(abs(q0-ref['q']))>np.deg2rad(.25)):
        raise RuntimeError('Current stationary tool does not match the observed rear pose')
    if (GEOMETRY/'scene.npy').exists():
        measured=read(GEOMETRY/'geometry.json')
        obs=np.load(GEOMETRY/'scene.npy')
    else:
        measured,obs=geometry()
    _,_,_,_,_,g,links,offset,bias,_=scene(
        arm,np.asarray(support['tcp_pose_m_wxyz']),np.asarray(support['q_rad']))
    local=(obs-bias[:3,3])@bias[:3,:3]
    pedestal=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
    obs=obs[~pedestal]
    scene_tree=cKDTree(obs)
    nearby=obs[np.all((obs>=[-.18,-.78,-.05])&(obs<=[.295,-.505,.235]),axis=1)]
    # The shell is the intentional contact volume. The arm, fixed screws,
    # guide below it and propellers stay in the independently checked set.
    tail=np.asarray(measured['tail'])
    shell=np.all((nearby>=[tail[0]-.006,tail[1]-.033,.038])&
                 (nearby<=[tail[0]+.052,tail[1]+.035,.091]),axis=1)
    fixture=nearby[~shell]
    qlim=np.array(r.info().q_min),np.array(r.info().q_max)
    model=Model(r)
    rejects={}
    rejected_end=[]

    def gaps(p):
        T=from_wxyz(p)
        return np.array([point_distance(scene_tree,T,*box)*1000. for box in OPEN_BOXES])

    def check_path(a,b,q):
        minima=np.full(3,np.inf)
        cond_max=0.
        for i,p in enumerate(sample_path(np.array(a),np.array(b))):
            if i:
                ok,qn=model.reachable(p.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(qn)-q))>np.deg2rad(4.):
                    return None,('ik',i)
                q=np.asarray(qn)
            sigma,cond=jacobian_metrics(q,g)
            links_gap=margins_at(q,g,links,offset,bias,OPEN_BOXES,scene_tree,qlim)
            s=gaps(p)
            mins=np.array([min(s[:3]),min(s[3:]),links_gap[1]])
            if (np.any(mins<[PALM_MARGIN,OPEN_MARGIN,24.]) or links_gap[2]<5.2
                    or sigma<.079 or cond>14.):
                return None,('path_margin',i,np.round(mins,2).tolist(),round(sigma,4),round(cond,2))
            minima=np.minimum(minima,mins)
            cond_max=max(cond_max,cond)
        return dict(goal=np.asarray(b).tolist(),q=q.tolist(),minimum_margins_mm=minima.tolist(),
                    max_jacobian_condition=cond_max),None

    goals=[]
    for x,z,dy,pitch_bias,yaw_bias in product(
            (tail[0]+.029,tail[0]+.026,tail[0]+.032,tail[0]+.022,tail[0]+.019),
            (.064,.067,.070,.073),(-.0018,0.,.0018),(-.7,0.),(-.9,0.,.9)):
        y=measured['shell_midpoint_y_m']+dy
        T=tool_transform(x,y,z,measured['yaw_deg']+yaw_bias,measured['pitch_deg']+pitch_bias)
        c=clearances(T,nearby,OPEN_BOXES)
        clear=closing_clearance(T,fixture) if min(c[:3])>=PALM_MARGIN and min(c[3:])>=OPEN_MARGIN else None
        deviation=abs(x-measured['initial_model_broad_pad_tcp_x_m'])*1000.
        goal=dict(tcp=pose(T).tolist(),open_gaps_mm=c.tolist(),close_fixture_margin_mm=clear,
                  setback_to_demo_geometry_mm=deviation)
        rejected_end.append(goal)
        if clear is None or clear<FIXTURE_MARGIN:
            continue
        score=min(clear,min(c[3:]),7.)-.13*deviation-.10*abs(z-.065)*1000.
        goals.append((score,goal))
    selected=None
    for _,goal in sorted(goals,key=lambda row:-row[0]):
        end=np.asarray(goal['tcp'])
        direct,why=check_path(start,end,q0)
        if direct:
            selected=dict(**goal,route=[direct],at_grasp_position=True)
            break
        key=str(why)
        rejects[key]=rejects.get(key,0)+1
        middle=end.copy()
        middle[:3]=start[:3]+.48*(end[:3]-start[:3])
        middle[2]=start[2]+.003
        first,why=check_path(start,middle,q0)
        if not first:
            continue
        second,why=check_path(middle,end,np.asarray(first['q']))
        if second:
            selected=dict(**goal,route=[first,second],at_grasp_position=True)
            break
    if not selected:
        # Stop behind the shell with the proposed fixture correction visible.
        # This gives a current approach image even when the pad sweep is blocked.
        for x0,z0 in product((.129,.123,.116,.109),(.075,.079,.071)):
            end=pose(tool_transform(x0,measured['shell_midpoint_y_m'],z0,
                                     measured['yaw_deg'],measured['pitch_deg']))
            route,why=check_path(start,end,q0)
            if route:
                selected=dict(tcp=end.tolist(),route=[route],at_grasp_position=False)
                break
    best=sorted(rejected_end,key=lambda x:-min(x['open_gaps_mm']))[:8]
    info=dict(start=start.tolist(),q0=q0.tolist(),geometry=measured,selected=selected,
              candidate_endpoints_passed=len(goals),route_rejections=rejects,best_checked_endpoints=best,
              settings=read(LIMITS),minimums_mm=dict(open_fingers=OPEN_MARGIN,palm=PALM_MARGIN,fixture=FIXTURE_MARGIN),
              reference=str(REAR/'rear_low/rgb/002.png'))
    return info,gaps,check_path,g,qlim


def execute(arm,p,gaps,check_path,geometry,qlim,out):
    robot=arm.robot
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.00085
    runner.GATE_ANGLE=.010
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.052,max_linear_m_s2=.022,
                     max_force_change_n=p['settings']['force_change_stop_n'],
                     contact_wrench_limit_n_nm=[p['settings']['absolute_axis_force_stop_n']]*3+
                                                [p['settings']['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**data):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data,flush=True)

        try:
            with serial_port('/dev/ttyUSB0') as fd:
                match=[]
                for profile in (PROFILE,HD):
                    with closing(Orbbec(profile[2],exact_rgb=profile,exact_depth=profile)) as cam:
                        if cam.metadata['serial']!=SERIAL:
                            raise RuntimeError('Wrong wrist camera')
                        match=verify_camera(Path(p['reference']),cam,out)
                    if match:
                        break
                if not match:
                    raise RuntimeError('Wrist camera gave no fresh frames for scene agreement')
                base=runner.baseline(robot,Mode.IDLE,np.asarray(p['start']),fd)
                log('preflight',image_agreement=match,wrench=base.tolist(),gripper=open_status(fd))
                def guard(device,mode):
                    r=robot_sample(device,mode)
                    w=r['wrench']
                    d=w-base
                    now=[max(abs(w[:3])),np.linalg.norm(d[:3]),max(abs(w[3:])),np.linalg.norm(d[3:])]
                    thresholds=[p['settings'][x] for x in ('absolute_axis_force_stop_n','force_change_stop_n',
                                                'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    c=gaps(r['tcp_pose_m_wxyz'])
                    q=np.array(device.states().q)
                    sigma,cond=jacobian_metrics(q,geometry)
                    if any(x>=y for x,y in zip(now,thresholds)):
                        raise RuntimeError(f'Configured force or torque protection reached: {np.round(now,2)}')
                    if (min(c[:3])<PALM_MARGIN or min(c[3:])<OPEN_MARGIN
                            or sigma<.079 or cond>14. or min(np.minimum(q-qlim[0],qlim[1]-q))<np.deg2rad(4.7)):
                        log('path_stop',gaps_mm=c.tolist(),condition=cond,tcp=r['tcp_pose_m_wxyz'].tolist())
                        raise RuntimeError('Open-jaw route margin or joint configuration no longer agrees')
                    return r
                runner.robot_sample=guard
                for i,item in enumerate(p['selected']['route']):
                    start=guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                    q=np.array(robot.states().q)
                    end=np.array(item['goal'])
                    review,why=check_path(start,end,q)
                    if not review:
                        raise RuntimeError(f'Actual open-jaw approach failed after preflight: {why}')
                    open_status(fd,startup=True)
                    with motion_mode(robot,Mode,True,controls,log) as mode:
                        guard(robot,mode)
                        robot.SetNullSpacePosture(q.tolist())
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        runner.LINEAR_SPEED=.004
                        runner.execute(robot,start,end,f'open_broad_pad_approach_{i+1}',base,controls,fd,log)
                last=guard(robot,Mode.IDLE)
                state=open_status(fd,startup=True)
                result=dict(stopped=robot.stopped(),mode=robot.mode().name,q=list(robot.states().q),
                            tcp=last['tcp_pose_m_wxyz'].tolist(),jaw=state,
                            wrench=last['wrench'].tolist(),actual_open_gaps_mm=gaps(last['tcp_pose_m_wxyz']).tolist(),
                            at_grasp_position=p['selected']['at_grasp_position'])
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as cam:
                    if cam.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong wrist camera')
                    save_snapshot(cam,out,robot=arm,timeout_s=12)
                log('finished',**result)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,gaps,check_path,geometry,qlim=make_plan(arm)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    setting=plan['selected']
    if setting and setting['at_grasp_position']:
        proposal=setting['tcp']
    else:
        m=plan['geometry']
        proposal=pose(tool_transform(m['initial_model_broad_pad_tcp_x_m'],m['shell_midpoint_y_m'],.064,
                                     m['yaw_deg'],m['pitch_deg']))
    plan['pad_projection']=report_targets(out,plan['geometry'],proposal)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if not setting:
        raise RuntimeError('No open-jaw pose passed the current three-view clearance checks')
    print('APPROACH_PLAN',json.dumps(setting),flush=True)
    execute(arm,plan,gaps,check_path,geometry,qlim,out)
