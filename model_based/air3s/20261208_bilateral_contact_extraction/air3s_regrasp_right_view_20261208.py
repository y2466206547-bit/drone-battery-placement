"""Take a verified, open-jaw oblique view of the opposite regrasp surface."""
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
from scipy.spatial.transform import Rotation

from air3s_exposed_battery_side_photo_20261208 import HD,scene,margins_at,samples
from air3s_bilateral_latch_photo_20261208 import pose
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,agreement,move_joint_alignment,read
from air3s_opposite_latch_clearance import forward
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_observation_20261208 import LEFT,SUPPORT,IN_PLACE_VIEWS,HAND,GUIDE,SIDE,UP
from air3s_regrasp_space_20261208 import STAGE
from policy.deployment.hand_eye import inverse
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

OUT=Path('/tmp/air3s-regrasp-right-view-20261208')
SERIAL='CV28460000FJ'


def plan(arm):
    robot=arm.robot
    start=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
    q0=np.array(robot.states().q)
    seen=read(STAGE/'result.json')
    support=read(SUPPORT/'device_readback.json')['robot_after']
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or arm.metadata['tool_readback']!=support['tool']
            or not within(start,np.array(seen['tcp']),.0006,.007)
            or np.max(abs(q0-seen['q']))>np.deg2rad(.22)):
        raise RuntimeError('Current arm or tool differs from the stationary rear image')
    _,_,_,tail,rough,geom,bounds,offset,bias,boxes=scene(
        arm,np.array(support['tcp_pose_m_wxyz']),np.array(support['q_rad']))
    tree=cKDTree(np.vstack([rough.data,observe(STAGE,HAND),observe(LEFT,HAND)]))
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    model=Model(robot)
    seeds=[np.array(read(IN_PLACE_VIEWS/'plan.json')['views']['right']['outward']['points'][-1]['stop_q'])]
    def inspect(q):
        return margins_at(q,geom,bounds,offset,bias,boxes,tree,qlimits)

    def joint_check(a,b,start_pose,end_pose):
        dl=b-a
        corridor=0.
        min_values=np.full(3,np.inf)
        for u in np.linspace(0.,1.,max(40,int(np.ceil(max(abs(dl))/.026))+1)):
            q=a+u*dl
            v=inspect(q)
            if np.any(v<[27.,25.,5.7]):
                return None
            min_values=np.minimum(min_values,v)
            tcp=(bias@forward(q,geom)[-1]@offset)[:3,3]
            linear=(1-u)*start_pose[:3]+u*end_pose[:3]
            corridor=max(corridor,float(np.linalg.norm(tcp-linear)))
        return dict(margins=min_values.tolist(),maximum_model_corridor_m=corridor)

    high=start.copy()
    high[2]+=.133
    q=q0.copy()
    mins=np.full(3,np.inf)
    for p in samples(start,high):
        ok,qn=model.reachable(p.tolist(),q.tolist(),False)
        if not ok or max(abs(np.asarray(qn)-q))>np.deg2rad(4.):
            raise RuntimeError('The rear lift IK moved outside its checked branch')
        q=np.asarray(qn)
        v=inspect(q)
        if np.any(v<[22.,24.,5.3]):
            raise RuntimeError(f'The open-jaw rear lift lacks clearance: {v}')
        mins=np.minimum(mins,v)
    high_q=q.copy()
    aim=tail+.023*GUIDE-.016*SIDE+.013*UP
    candidates=[]
    for bearing,distance,elevation,roll in product((33.,39.,27.,45.),(.30,.34,.27),(.14,.17,.11),(90.,75.,105.)):
        a=np.deg2rad(bearing)
        camera_center=aim-distance*(np.cos(a)*GUIDE+np.sin(a)*SIDE)+elevation*UP
        z=aim-camera_center
        z/=np.linalg.norm(z)
        y=-UP+z*(z@UP)
        y/=np.linalg.norm(y)
        x=np.cross(y,z)
        cam=np.eye(4)
        cam[:3,:3]=np.column_stack([x,y,z])@Rotation.from_euler('z',roll,degrees=True).as_matrix()
        cam[:3,3]=camera_center
        goal=pose(cam@inverse(HAND))
        if not .128<goal[2]<.30:
            continue
        for seed in (seeds[0],high_q):
            ok,v=model.reachable(goal.tolist(),seed.tolist(),False)
            if not ok or max(abs(np.asarray(v)-high_q))>np.deg2rad(135.):
                continue
            q_end=np.asarray(v)
            if min(inspect(q_end)-[29.,25.,6.])<0:
                continue
            route=joint_check(high_q,q_end,high,goal)
            if not route:
                continue
            candidates.append(dict(goal=goal.tolist(),q=q_end.tolist(),bearing_deg=bearing,
                                   distance_m=distance,height_m=elevation,roll_deg=roll,**route))
            break
        if len(candidates)>=5:
            break
    best=max(candidates,key=lambda x:x['margins'][0]+max(0.,40.-abs(x['bearing_deg']-39.))*0.7) if candidates else None
    return dict(start=start.tolist(),q0=q0.tolist(),high=high.tolist(),high_q=high_q.tolist(),
                lift_margins=mins.tolist(),right=best,candidates=candidates,
                limits=read(LEFT/'plan.json')['configuration']),joint_check


def execute(arm,p,verify_joint,out):
    r=arm.robot
    settings=p['limits']
    qlim=np.asarray(r.info().q_min),np.asarray(r.info().q_max)
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.00105
    runner.GATE_ANGLE=.015
    config=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.1,
                   max_force_change_n=settings['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[settings['absolute_axis_force_stop_n']]*3+
                                              [settings['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    with (out/'motion_events.jsonl').open('x',buffering=1) as file:
        def log(event,**data):
            file.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data,flush=True)

        try:
            with serial_port('/dev/ttyUSB0') as port:
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong wrist camera')
                    a=agreement(camera,STAGE/'rgb/002.png',(276,276,130,178))
                start=np.array(p['start'])
                base=runner.baseline(r,Mode.IDLE,start,port)
                log('preflight',agreement=a,wrench=base.tolist(),jaw=open_status(port))
                def guard(robot,mode):
                    s=robot_sample(robot,mode)
                    w=s['wrench']
                    d=w-base
                    vals=[np.max(abs(w[:3])),np.linalg.norm(d[:3]),np.max(abs(w[3:])),np.linalg.norm(d[3:])]
                    caps=[settings[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                               'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    if any(a>=b for a,b in zip(vals,caps)):
                        log('wrench_stop',magnitudes=[float(x) for x in vals])
                        raise RuntimeError('Configured force or torque limit reached')
                    q=np.array(robot.states().q)
                    if np.min(np.minimum(q-qlim[0],qlim[1]-q))<np.deg2rad(4.6):
                        raise RuntimeError('Joint reserve below checked limit')
                    return s
                runner.robot_sample=guard
                with motion_mode(r,Mode,True,config,log) as mode:
                    guard(r,mode)
                    r.SetNullSpacePosture(list(r.states().q))
                    r.SetNullSpaceObjectives(0.,0.,1.)
                    runner.LINEAR_SPEED=.016
                    runner.execute(r,start,np.array(p['high']),'open_rear_lift',base,config,port,log)
                high=np.array(r.states().tcp_pose)
                q=np.array(r.states().q)
                end=np.array(p['right']['goal'])
                q_end=np.array(p['right']['q'])
                measured=verify_joint(q,q_end,high,end)
                if not measured or np.max(abs(q-p['high_q']))>np.deg2rad(3.):
                    raise RuntimeError('Rechecked right sweep differs from the approved geometric route')
                log('right_sweep_checked',**measured)
                move_joint_alignment(r,high,q,q_end,end,guard,port,log,measured['maximum_model_corridor_m'])
                with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong wrist camera')
                    save_snapshot(camera,out,robot=arm,timeout_s=12)
                done=dict(tcp=list(r.states().tcp_pose),q=list(r.states().q),jaw=open_status(port,startup=True),
                          already_stopped=r.stopped(),bearing_deg=p['right']['bearing_deg'])
                (out/'result.json').write_text(json.dumps(done,indent=2)+'\n')
                log('finished',**done)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    result,verify_joint=plan(arm)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    (out/'plan.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['right'] is None:
        raise RuntimeError('No elevated right side view passed the measured clearance and IK check')
    print('RIGHT_VIEW_PLAN',json.dumps(result['right']),flush=True)
    execute(arm,result,verify_joint,out)
