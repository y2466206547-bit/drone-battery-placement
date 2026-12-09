"""Take a fresh left oblique measurement at the 80 mm supported stop."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
import itertools
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_bilateral_latch_photo_20261208 import pose,samples
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import ARCHIVE,HAND_EYE,LIMITS,RESOURCE,UP,agreement,ordinary_start,read
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_prepare_for_guided_insertion_plan import observe,reserve
from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_regrasp_right_oblique_20261208 import verify_camera
from policy.deployment.hand_eye import from_wxyz,inverse
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

SUPPORT=ARCHIVE/'20261208T071045.149817Z'
IN_PLACE_VIEWS=ARCHIVE/'20261208T034339.066441Z'
PULL=ARCHIVE/'20261208T064441.132285Z'
PRIOR_LEFT=ARCHIVE/'20261208T053314.472693Z'
OUT=Path('/tmp/air3s-reset80-left-photo-20261208')
HD=(1280,800,10)


def scene(arm,start,q):
    hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
    f=np.asarray(read(PULL/'plan.json')['guide']['guide_forward_world'])
    side=np.cross(UP,f)
    tail=np.array(read(SUPPORT/'support_observation.json')['after_button_world_mm'])*.001
    tail[1]=-.6439
    static=[]
    for folder in (IN_PLACE_VIEWS/'left/hd',IN_PLACE_VIEWS/'right/halt_hd'):
        cloud=observe(folder,hand)
        existing_battery=np.all((cloud>=[.118,-.681,.027])&(cloud<=[.250,-.601,.116]),axis=1)
        static.append(cloud[~existing_battery])
    current=observe(SUPPORT,hand)
    # The new sweep must clear the now-projecting battery volume.
    enclosure=np.asarray([tail+x*f+y*side+(z-tail[2])*UP for x,y,z in itertools.product(
                         np.arange(-.005,.091,.010),np.arange(-.025,.026,.009),
                         np.arange(.047,.088,.008))])
    tree=cKDTree(np.vstack([current,*static,enclosure]))
    geom,bounds=load_geometry(RESOURCE)
    offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias=from_wxyz(start)@inverse(forward(q,geom)[-1]@offset)
    if np.linalg.norm(bias[:3,3])>.008:
        raise RuntimeError('Tool geometry disagrees with the measured support pose')
    boxes=OPEN
    return hand,f,side,tail,tree,geom,bounds,offset,bias,boxes


def margins_at(q,geom,bounds,offset,bias,boxes,tree,limits):
    links=[bias@link for link in forward(q,geom)]
    tool=links[-1]@offset
    return np.array([min(point_distance(tree,tool,*b) for b in boxes)*1000.,
                     min(point_distance(tree,tf,*b) for tf,b in zip(links,bounds))*1000.,
                     reserve(q,limits)])


def plan(arm):
    robot=arm.robot
    start,q0=ordinary_start(arm,SUPPORT)
    hand,f,side,tail,tree,geom,bounds,offset,bias,boxes=scene(arm,start,q0)
    model=Model(robot)
    limits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    known=read(IN_PLACE_VIEWS/'plan.json')['views']['left']['outward']['points'][0]
    old_tcp=np.asarray(known['goal'])
    old_joint=np.asarray(known['stop_q'])
    prior_left=read(PRIOR_LEFT/'result.json')
    prior_tcp=np.asarray(prior_left['robot_tcp'])
    prior_joint=np.asarray(prior_left['q_rad'])

    def inspect(q):
        return margins_at(q,geom,bounds,offset,bias,boxes,tree,limits)

    def cartesian(start_pose,q0,sequence):
        prev=start_pose
        q=q0.copy()
        minima=np.full(3,np.inf)
        route=[]
        last_gap=inspect(q)[0]
        for name,end in sequence:
            path=samples(prev,end)
            for i,p in enumerate(path):
                if i:
                    ok,sol=model.reachable(p.tolist(),q.tolist(),False)
                    if not ok or np.max(abs(np.asarray(sol)-q))>np.deg2rad(4.):
                        return None,(name,'IK or branch change',i)
                    q=np.asarray(sol)
                values=inspect(q)
                sigma,condition=jacobian_metrics(q,geom)
                if sigma<.083 or condition>13.2:
                    return None,(name,'jacobian',i,sigma,condition)
                minima=np.minimum(minima,values)
                departing=(name=='rear_clearance' and values[0]>0. and values[0]>=last_gap-.10)
                if name=='rear_clearance' and i==len(path)-1 and values[0]<22.:
                    return None,(name,'retreat does not reach open clearance',values.tolist())
                if values[1]<23. or values[2]<5. or (values[0]<22. and not departing):
                    return None,(name,'margins',values.tolist(),i)
                last_gap=values[0]
            route.append(dict(name=name,goal=end.tolist(),goal_q=q.tolist()))
            prev=end
        return dict(points=route,margins=minima.tolist(),last_q=q.tolist()),None

    def joint_part(a,b):
        lower=np.full(3,np.inf)
        sig_min=np.inf
        c_max=0.
        for u in np.linspace(0.,1.,max(48,int(np.ceil(max(abs(b-a))/.022))+1)):
            q=a+u*(b-a)
            margins=inspect(q)
            lower=np.minimum(lower,margins)
            sigma,condition=jacobian_metrics(q,geom)
            sig_min=min(sig_min,sigma)
            c_max=max(c_max,condition)
            if min(margins-[22.,24.,5.2])<0. or sigma<.083 or condition>13.2:
                return None
        return dict(minimum_clearances=lower.tolist(),minimum_scaled_sigma=sig_min,maximum_condition=c_max)

    def aim_view(distance,bearing,height,roll):
        aim=tail+.033*f+.021*side+.001*UP
        angle=np.deg2rad(bearing)
        pc=aim+distance*(-np.cos(angle)*f+np.sin(angle)*side)+height*UP
        z=aim-pc
        z/=np.linalg.norm(z)
        y=-UP+z*(z@UP)
        y/=np.linalg.norm(y)
        x=np.cross(y,z)
        cam=np.eye(4)
        cam[:3,:3]=np.column_stack((x,y,z))@Rotation.from_euler('z',roll,degrees=True).as_matrix()
        cam[:3,3]=pc
        return pose(cam@inverse(hand))

    options=[]
    for back,raise_by,offset_y in itertools.product((.036,.044,.052),(.135,.156),(.0,.015)):
        retreat=start.copy()
        retreat[:3]-=back*f
        high=retreat.copy()
        high[2]+=raise_by
        high[:3]+=offset_y*side
        staged,why=cartesian(start,q0,[('rear_clearance',retreat),('rear_high',high)])
        if not staged:
            options.append((back,raise_by,offset_y,why))
            continue
        G=np.asarray(staged['last_q'])
        aims=[]
        for shift,up in ((.004,-.010),(.004,0.),(.0,.015),(-.008,-.004)):
            v=prior_tcp.copy()
            v[:3]+=shift*f+up*UP
            aims.append(('refresh_prior_left_oblique',v))
        for shift,up,span in itertools.product((-.049,-.065,-.031),(.002,.024,-.016),(0.,.020)):
            v=old_tcp.copy()
            v[:3]+=shift*f+up*UP+span*side
            aims.append(('updated_left_view',v))
        for d,a,h,r in itertools.product((.235,.265,.29),(54.,61.,48.),(.041,.070),(90.,)):
            aims.append(('new_left_oblique',aim_view(d,a,h,r)))
        candidates=[]
        for label,v in aims:
            if not .082<v[2]<.26:
                continue
            for seed in (prior_joint,G,old_joint):
                yes,q_end=model.reachable(v.tolist(),seed.tolist(),False)
                if not yes or np.max(abs(np.asarray(q_end)-G))>np.deg2rad(133.):
                    continue
                q_end=np.asarray(q_end)
                if reserve(q_end,limits)<5.5:
                    continue
                clearance=joint_part(G,q_end)
                if not clearance:
                    continue
                camera=from_wxyz(v)@hand
                direction=tail+.032*f+.016*side+.002*UP-camera[:3,3]
                bearing=float(np.rad2deg(np.arctan2(direction@(-side),direction@f)))
                look=Rotation.from_matrix(camera[:3,:3]).inv().apply(direction)
                center_deviation=float(np.rad2deg(np.arctan2(np.linalg.norm(look[:2]),look[2])))
                if not 40.<=bearing<=75. or center_deviation>20.:
                    continue
                candidates.append(dict(label=label,goal=v.tolist(),goal_q=q_end.tolist(),**clearance,
                                       bearing_deg=bearing,camera_axis_deviation_deg=center_deviation,
                                       expected_object_dist_m=float(np.linalg.norm(direction))))
                break
            if len(candidates)>=3:
                break
        if candidates:
            picked=min(candidates,key=lambda x:(x['camera_axis_deviation_deg']+abs(x['bearing_deg']-51)*.20-.10*x['minimum_clearances'][0]))
            return dict(start=start.tolist(),start_q=q0.tolist(),staging=staged,side=picked,tail=tail.tolist(),
                        f=f.tolist(),configuration=read(LIMITS),capture=str(SUPPORT))
        options.append((back,raise_by,offset_y,'no joint route'))
    raise RuntimeError(f'No checked left approach to the protruding battery: {options}')


def capture(arm,report):
    robot=arm.robot
    start,q0=ordinary_start(arm,SUPPORT)
    if not within(start,np.asarray(report['start']),.0006,.008) or np.max(abs(q0-report['start_q']))>np.deg2rad(.22):
        raise RuntimeError('Current arm differs from checked trajectory start')
    hand,f,side,tail,tree,geom,bounds,offset,bias,boxes=scene(arm,start,q0)
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    limits=report['configuration']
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
    out=new_directory(OUT)
    print('OUTPUT',out,flush=True)
    (out/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**fields),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,fields.get('detail',fields.get('segment','')),flush=True)

        try:
            with serial_port('/dev/ttyUSB0') as port:
                with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                    serial=read(SUPPORT/'device_readback.json')['camera_serial']
                    if camera.metadata['serial']!=serial:
                        raise RuntimeError('Wrong wrist camera')
                    scores=verify_camera(SUPPORT/'rgb/002.png',camera,out)
                    if not scores:
                        raise RuntimeError('No matching live rear image before left-side photography')
                baseline=runner.baseline(robot,Mode.IDLE,start,port)
                log('preflight',wrench_world=baseline.tolist(),opening=open_status(port),still_supported_scores=scores)

                def guard(rr,mode):
                    sample=robot_sample(rr,mode)
                    w=sample['wrench']
                    delta=w-baseline
                    vals=(np.max(abs(w[:3])),np.linalg.norm(delta[:3]),np.max(abs(w[3:])),np.linalg.norm(delta[3:]))
                    stops=(limits['absolute_axis_force_stop_n'],limits['force_change_stop_n'],
                           limits['absolute_axis_torque_stop_nm'],limits['torque_change_stop_nm'])
                    if any(a>=b for a,b in zip(vals,stops)):
                        log('wrench_stop',wrench_world=w.tolist(),magnitudes=[float(x) for x in vals])
                        raise RuntimeError('Configured force or torque threshold reached')
                    q=np.asarray(rr.states().q)
                    sigma,condition=jacobian_metrics(q,geom)
                    if reserve(q,qlimits)<4.6 or sigma<.083 or condition>13.2:
                        raise RuntimeError(f'Joint configuration left the checked range: {sigma:.4f}, {condition:.2f}')
                    return sample

                runner.robot_sample=guard
                with motion_mode(robot,Mode,True,config,log) as mode:
                    for leg in report['staging']['points']:
                        actual=guard(robot,mode)['tcp_pose_m_wxyz']
                        robot.SetNullSpacePosture(np.asarray(robot.states().q).tolist())
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        runner.LINEAR_SPEED=.009 if leg['name']=='rear_clearance' else .014
                        runner.execute(robot,actual,np.asarray(leg['goal']),leg['name'],baseline,config,port,log)

                q=np.asarray(robot.states().q)
                v=np.asarray(report['side']['goal_q'])
                if np.max(abs(q-report['staging']['last_q']))>np.deg2rad(4.):
                    raise RuntimeError('Staging configuration did not match the planned side route')
                minimum=np.full(3,np.inf)
                for u in np.linspace(0.,1.,max(48,int(np.ceil(max(abs(v-q))/.018))+1)):
                    qi=q+u*(v-q)
                    clearance=margins_at(qi,geom,bounds,offset,bias,boxes,tree,qlimits)
                    minimum=np.minimum(minimum,clearance)
                    sigma,cond=jacobian_metrics(qi,geom)
                    if min(clearance-[22.,24.,5.2])<0. or sigma<.083 or cond>13.2:
                        raise RuntimeError(f'Actual joint sweep fails clearance or condition: {clearance}, {sigma}, {cond}')
                delta=v-q
                mode=Mode.NRT_JOINT_POSITION
                duration=max(4.,float(np.max(abs(delta))/.047))
                speed=np.maximum(abs(delta)/duration,.00025)
                try:
                    robot.SwitchMode(mode)
                    guard(robot,mode)
                    open_status(port)
                    robot.SendJointPosition(v.tolist(),[0.]*7,[0.]*7,speed.tolist(),np.maximum(speed*2.2,.001).tolist())
                    log('joint_sweep',minimum_margins=minimum.tolist())
                    deadline=time.monotonic()+duration+8.
                    next_jaw=0.
                    calm=0
                    while time.monotonic()<deadline:
                        s=guard(robot,mode)
                        actual=np.asarray(robot.states().q)
                        u=np.clip((actual-q)@delta/(delta@delta),0.,1.)
                        err=float(np.rad2deg(np.max(abs(actual-q-u*delta))))
                        log('feedback',tcp=s['tcp_pose_m_wxyz'].tolist(),wrench_world=s['wrench'].tolist(),
                            joint_line_error_deg=err)
                        if err>.6:
                            raise RuntimeError(f'Deviation from checked joint sweep {err:.2f}°')
                        if time.monotonic()>=next_jaw:
                            open_status(port)
                            next_jaw=time.monotonic()+.15
                        near=(np.max(abs(actual-v))<np.deg2rad(.12) and np.linalg.norm(s['tcp_vel'][:3])<.001 and
                              np.linalg.norm(s['tcp_vel'][3:])<.015 and
                              within(s['tcp_pose_m_wxyz'],np.array(report['side']['goal']),.0014,.017))
                        calm=calm+1 if near else 0
                        if calm>=6:
                            break
                        time.sleep(.025)
                    else:
                        raise TimeoutError('Side observation pose did not settle')
                finally:
                    robot.Stop()
                    deadline=time.monotonic()+2.
                    while robot.connected() and (not robot.stopped() or robot.mode()!=Mode.IDLE) and time.monotonic()<deadline:
                        time.sleep(.025)
                    if not robot.connected() or not robot.stopped() or robot.mode()!=Mode.IDLE:
                        raise RuntimeError('Cannot confirm Flexiv stationary IDLE')
                    log('stop_confirmed',tcp=list(robot.states().tcp_pose))
                state=open_status(port,startup=True)
                with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
                    if camera.metadata['serial']!=serial:
                        raise RuntimeError('Wrong wrist camera for oblique photo')
                    save_snapshot(camera,out,robot=arm,timeout_s=12)
                result=dict(robot_tcp=list(robot.states().tcp_pose),q_rad=list(robot.states().q),gripper=state,
                            camera_bearing_deg=report['side']['bearing_deg'],fixture_motion_command_count=0,
                            arm_stopped=robot.stopped(),mode=robot.mode().name,
                            wrench_world=list(robot.states().ext_wrench_in_world))
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                log('finished',**result)
        except BaseException as e:
            log('aborted',detail=str(e))
            raise


if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    result=plan(arm)
    print('CHECKED',result['side'],flush=True)
    capture(arm,result)
