"""Leave the poorly conditioned right-view route; capture from a small angle if viable."""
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

from air3s_bilateral_latch_photo_20261208 import pose
from air3s_exposed_battery_side_photo_20261208 import HD,scene,margins_at,samples
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,agreement,move_joint_alignment,read
from air3s_opposite_latch_clearance import forward
from air3s_prepare_for_guided_insertion_plan import observe
from air3s_regrasp_observation_20261208 import LEFT,SUPPORT,HAND,UP
from air3s_regrasp_space_20261208 import STAGE
from air3s_regrasp_right_stop_capture_20261208 import RUN
from policy.deployment.hand_eye import inverse,from_wxyz
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

OUT=Path('/tmp/air3s-regrasp-right-recovery-20261208')
SERIAL='CV28460000FJ'


def jacobian_metrics(q,geometry):
    cols=[]
    for dq in np.eye(7)*.00001:
        a=forward(q-dq,geometry)[-1]
        b=forward(q+dq,geometry)[-1]
        angular=Rotation.from_matrix(b[:3,:3]@a[:3,:3].T).as_rotvec()
        cols.append(np.r_[b[:3,3]-a[:3,3],.25*angular]/.00002)
    singular=np.linalg.svd(np.stack(cols,axis=1),compute_uv=False)
    return float(singular[-1]),float(singular[0]/singular[-1])


def archive_motion_state(arm):
    robot=arm.robot
    settings=read(RUN/'plan.json')
    stop=read(RUN/'halt_hd/readback.json')
    support=read(SUPPORT/'device_readback.json')['robot_after']
    start=robot_sample(robot,Mode.IDLE)
    q0=np.asarray(robot.states().q)
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or arm.metadata['tool_readback']!=support['tool']
            or not within(start['tcp_pose_m_wxyz'],stop['tcp'],.00065,.008)
            or np.max(abs(q0-stop['q']))>np.deg2rad(.24)):
        raise RuntimeError('Robot or active tool no longer matches the measured stationary stop')
    _,_,_,_,draft,geom,bounds,offset,bias,boxes=scene(
        arm,np.array(support['tcp_pose_m_wxyz']),np.array(support['q_rad']))
    # The paused camera sees the fixed pedestal at the lower left. Its points
    # around local Z=149 mm are the underside of the link1 joint clearance.
    halt=observe(RUN/'halt_hd',HAND)
    local=(halt-bias[:3,3])@bias[:3,:3]
    pedestal=(np.linalg.norm(local[:,:2],axis=1)<=.080)&(local[:,2]>=-.003)&(local[:,2]<=.150)
    tree=cKDTree(np.vstack([draft.data,observe(STAGE,HAND),observe(LEFT,HAND),halt[~pedestal]]))
    qlim=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    return start['tcp_pose_m_wxyz'],q0,settings,geom,bounds,offset,bias,boxes,tree,qlim


def make_plan(arm):
    start,q0,old,geom,bounds,offset,bias,boxes,tree,qlim=archive_motion_state(arm)
    model=Model(arm.robot)
    high=np.array(old['high'])
    high_q=np.array(old['high_q'])
    rear=np.array(read(STAGE/'result.json')['tcp'])
    def inspect(q):
        return margins_at(q,geom,bounds,offset,bias,boxes,tree,qlim)
    def recovery(a,b,start_pose,end_pose,min_sigma):
        delta=b-a
        margins=np.full(3,np.inf)
        corr=0.
        min_value=np.inf
        for u in np.linspace(0.,1.,max(30,int(np.ceil(max(abs(delta))/.025))+1)):
            q=a+u*delta
            sigma,_=jacobian_metrics(q,geom)
            m=inspect(q)
            if np.any(m<[23.,24.,5.2]) or sigma<min_sigma:
                print('RECOVERY_REJECTED',float(u),m.round(3).tolist(),sigma,flush=True)
                return None
            min_value=min(sigma,min_value)
            margins=np.minimum(m,margins)
            tcp=(bias@forward(q,geom)[-1]@offset)[:3,3]
            corr=max(corr,float(np.linalg.norm(tcp-((1-u)*start_pose[:3]+u*end_pose[:3]))))
        return dict(minimum_geometry_margins=margins.tolist(),minimum_scaled_jacobian_sigma=min_value,
                    maximum_model_corridor_m=corr)
    values=jacobian_metrics(q0,geom)
    route=recovery(q0,high_q,start,high,values[0]-.0015)
    if not route:
        raise RuntimeError('Could not certify the route toward better conditioning')
    def cartesian(a,b,seed):
        minima=np.full(3,np.inf)
        singular_min=np.inf
        for p in samples(a,b):
            ok,q=model.reachable(p.tolist(),seed.tolist(),False)
            if not ok or np.max(abs(np.asarray(q)-seed))>np.deg2rad(4.):
                return None
            seed=np.asarray(q)
            sigma,_=jacobian_metrics(seed,geom)
            margins=inspect(seed)
            if sigma<.083 or np.any(margins<[22.,23.,5.2]):
                return None
            singular_min=min(singular_min,sigma)
            minima=np.minimum(minima,margins)
        return dict(goal=b.tolist(),q=seed.tolist(),minimum_scaled_jacobian_sigma=singular_min,
                    minimum_geometry_margins=minima.tolist())
    final=cartesian(high,rear,high_q)
    if not final:
        raise RuntimeError('Could not certify return to the recorded rear observation point')

    aim=np.array([.175,-.665,.057])
    choices=[]
    for x,y,z in product((-.055,-.080,-.100),(-.754,-.735,-.771),(.206,.228,.250)):
        center=np.array([x,y,z])
        heading=aim-center
        heading/=np.linalg.norm(heading)
        vertical=-UP+heading*(heading@UP)
        vertical/=np.linalg.norm(vertical)
        cam=np.eye(4)
        cam[:3,:3]=np.column_stack([np.cross(vertical,heading),vertical,heading])
        cam[:3,3]=center
        T=cam@inverse(HAND)
        goal=pose(T)
        if goal[2]<.100 or np.linalg.norm(goal[:3]-high[:3])>.18:
            continue
        sample_right=np.array([[x0,-.667,z0] for x0,z0 in product((.160,.170,.183,.196),(.050,.058,.066))])
        startlocal=HAND[:3,3]
        local_targets=(sample_right-T[:3,3])@T[:3,:3]
        visible=0
        for target in local_targets:
            ray=startlocal+np.linspace(.05,.96,70)[:,None]*(target-startlocal)
            if not any(np.any(np.all((ray>=low+.005)&(ray<=up-.005),axis=1)) for low,up in boxes):
                visible+=1
        if visible<9:
            continue
        v=cartesian(high,goal,high_q)
        if not v or not cartesian(goal,high,np.array(v['q'])):
            continue
        v.update(right_surface_sample_rays_clear=visible,view_camera_position=center.tolist(),
                 lateral_bearing_deg=float(np.rad2deg(np.arctan2(aim[1]-y,aim[0]-x))))
        choices.append(v)
        if len(choices)>=5:
            break
    trial=max(choices,key=lambda v:(v['right_surface_sample_rays_clear'],v['lateral_bearing_deg'])) if choices else None
    record=dict(start=start.tolist(),q0=q0.tolist(),high=high.tolist(),high_q=high_q.tolist(),
                recovery=route,final=final,alternate_view=trial,settings=old['limits'],
                jacobian=dict(length_m=.25,stop={'sigma_min':values[0],'condition':values[1]},
                              planned_right=dict(zip(('sigma_min','condition'),jacobian_metrics(np.array(old['right']['q']),geom))),
                              rear=dict(zip(('sigma_min','condition'),jacobian_metrics(np.array(old['q0']),geom)))))
    return record,cartesian


def execute(arm,p,verify_cart,out):
    r=arm.robot
    limits=p['settings']
    qmin,qmax=np.asarray(r.info().q_min),np.asarray(r.info().q_max)
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.00105
    runner.GATE_ANGLE=.015
    config=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.075,
                   max_force_change_n=limits['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                              [limits['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    previous=[json.loads(l) for l in (RUN/'motion_events.jsonl').read_text().splitlines()]
    baseline=np.array(next(row['wrench'] for row in previous if row['event']=='preflight'))
    with (out/'motion_events.jsonl').open('x',buffering=1) as file:
        def log(event,**data):
            file.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data,flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port:
                with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong wrist camera')
                    unchanged=agreement(camera,RUN/'halt_hd/rgb/002.png',(696,353,259,253))
                s0=np.array(p['start'])
                station=runner.baseline(r,Mode.IDLE,s0,port)
                log('preflight',wrench_world=station.tolist(),original_reference_wrench=baseline.tolist(),
                    image_agreement=unchanged,jaw=open_status(port))
                def guard(robot,mode):
                    s=robot_sample(robot,mode)
                    w=s['wrench']
                    d=w-baseline
                    v=[np.max(abs(w[:3])),np.linalg.norm(d[:3]),np.max(abs(w[3:])),np.linalg.norm(d[3:])]
                    caps=[limits[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                             'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                    if any(a>=b for a,b in zip(v,caps)):
                        log('wrench_stop',magnitudes=[float(x) for x in v])
                        raise RuntimeError('Configured force or torque limit reached')
                    q=np.array(robot.states().q)
                    if np.min(np.minimum(q-qmin,qmax-q))<np.deg2rad(4.6):
                        raise RuntimeError('Joint reserve below checked limit')
                    return s
                runner.robot_sample=guard
                guard(r,Mode.IDLE)
                move_joint_alignment(r,s0,np.array(p['q0']),np.array(p['high_q']),np.array(p['high']),
                                     guard,port,log,p['recovery']['maximum_model_corridor_m'])
                high=np.array(p['high'])
                trial=p['alternate_view']
                def move(end,label,speed=.012):
                    actual=guard(r,Mode.IDLE)['tcp_pose_m_wxyz']
                    q=np.array(r.states().q)
                    if not verify_cart(actual,end,q):
                        raise RuntimeError(f'Actual {label} route failed the repeated clearance check')
                    with motion_mode(r,Mode,True,config,log) as mode:
                        guard(r,mode)
                        r.SetNullSpacePosture(q.tolist())
                        r.SetNullSpaceObjectives(0.,0.,1.)
                        runner.LINEAR_SPEED=speed
                        runner.execute(r,actual,end,label,baseline,config,port,log)
                if trial:
                    move(np.array(trial['goal']),'small_angle_right_rgbd')
                    with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                        if camera.metadata['serial']!=SERIAL:
                            raise RuntimeError('Wrong wrist camera')
                        folder=out/'right_alternate'
                        folder.mkdir()
                        save_snapshot(camera,folder,robot=arm,timeout_s=12)
                    move(high,'return_from_small_angle')
                move(np.array(p['final']['goal']),'return_to_rear_observation',.016)
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    if camera.metadata['serial']!=SERIAL:
                        raise RuntimeError('Wrong wrist camera')
                    folder=out/'rear_return'
                    folder.mkdir()
                    save_snapshot(camera,folder,robot=arm,timeout_s=12)
                state=dict(tcp=list(r.states().tcp_pose),q=list(r.states().q),jaw=open_status(port,startup=True),
                           stopped=r.stopped(),mode=r.mode().name,alternate_photo=trial is not None,
                           wrench=list(r.states().ext_wrench_in_world))
                (out/'result.json').write_text(json.dumps(state,indent=2)+'\n')
                log('finished',**state)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    p,check=make_plan(arm)
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    (out/'plan.json').write_text(json.dumps(p,indent=2)+'\n')
    print('PLAN',json.dumps(p),flush=True)
    execute(arm,p,check,out)
