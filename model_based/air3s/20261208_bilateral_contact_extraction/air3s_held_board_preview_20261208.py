"""Raise the removed battery and turn it nose-down to inspect the deposit board."""
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
import argparse
import json
from pathlib import Path
import signal
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from flexivrdk import Mode,Model

from air3s_exposed_battery_side_photo_20261208 import margins_at
from air3s_modelbased_bilateral_repeat_20261208 import CameraStream
from air3s_new_station_align_20261208 import ARCHIVE,LIMITS,RESOURCE,read
from air3s_opposite_latch_clearance import forward,load_geometry,point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN,CLOSED
from air3s_reset80_after_exit_clearance_20261208 import GripVision,held
from air3s_reset80_staged_camera_path_20261208 import repeated_photo_cloud
from air3s_regrasp_right_oblique_20261208 import PROFILE,SERIAL,sample_path,verify_camera
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from air3s_bilateral_latch_photo_20261208 import pose
from policy.deployment.hand_eye import from_wxyz,inverse
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

HELD=ARCHIVE/'20261208T090628.462456Z'
GRIP=ARCHIVE/'20261208T090137.767176Z'/'successful_rear_grip_reference.json'
SCENE=Path('/tmp/air3s-reset80-current-clearance-20261208/current_cloud.npy')
OUT=Path('/tmp/air3s-held-board-preview-20261208')
UP=np.array([0.,0.,1.])
BODY_LO=np.array([-.030,-.025,0.])
BODY_HI=np.array([.030,.025,.119])


def make_plan(arm):
    r=arm.robot
    start=robot_sample(r,Mode.IDLE)['tcp_pose_m_wxyz']
    q0=np.asarray(r.states().q)
    frame=read(HELD/'final/manifest.json')['devices']['robot']
    if not r.stopped() or r.busy() or not within(start,read(HELD/'result.json')['tcp'],.0007,.007) or (
            frame['tool_readback']!=arm.metadata['tool_readback']):
        raise RuntimeError('Robot is no longer in the measured exit hold')
    tool=from_wxyz(start)
    T_tool_body=inverse(np.asarray(read(GRIP)['T_battery_tcp_confirmed']))
    body=tool@T_tool_body
    newest=repeated_photo_cloud(HELD/'final')
    # The object in the jaw and the tool's own seen surfaces travel with the wrist.
    local=(newest-tool[:3,3])@tool[:3,:3]
    local_body=(newest-body[:3,3])@body[:3,:3]
    self_seen=np.all((local_body>=[-.037,-.031,-.009])&(local_body<=[.037,.033,.128]),axis=1)
    for lo,hi in np.r_[OPEN,CLOSED]:
        self_seen|=np.all((local>=lo-.009)&(local<=hi+.009),axis=1)
    original=np.load(SCENE)
    old=read(ARCHIVE/'20261208T072805.417877Z/lower_flank_review.json')['geometry']
    local=(original-np.asarray(old['rear_center_mm'])*.001)@np.asarray(old['current_frame'])[:3,:3]
    old_body=np.all((local>=[-.027,-.031,-.004])&(local<=[.027,.026,.119]),axis=1)
    observed=np.vstack((original[~old_body],newest[~self_seen]))
    geom,links=load_geometry(RESOURCE)
    offset=from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias=tool@inverse(forward(q0,geom)[-1]@offset)
    if np.linalg.norm(bias[:3,3])>.008:
        raise RuntimeError('Live TCP and arm model are inconsistent')
    nb=(observed-bias[:3,3])@bias[:3,:3]
    base=(np.linalg.norm(nb[:,:2],axis=1)<.08)&(nb[:,2]>-.004)&(nb[:,2]<.151)
    tree=cKDTree(observed[~base])
    limits=np.array(r.info().q_min),np.array(r.info().q_max)
    model=Model(r)
    jaws=np.r_[OPEN[:3],CLOSED]
    floor=float(np.percentile(observed[(np.abs(observed[:,1]-start[1])<.12)&
                                       (np.abs(observed[:,0]-start[0])<.19)&
                                       (observed[:,2]<.032),2],86))
    distance_cache={}

    def check(a,b,q,depart=False):
        q=np.asarray(q)
        minima=np.full(5,np.inf)
        max_condition=0.
        old_body_gap=None
        for i,p in enumerate(sample_path(np.array(a),np.array(b))):
            if i:
                ok,next_q=model.reachable(p.tolist(),q.tolist(),False)
                if not ok or max(abs(np.asarray(next_q)-q))>np.deg2rad(4):
                    return None,('inverse_kinematics',i)
                q=np.asarray(next_q)
            sigma,cond=jacobian_metrics(q,geom)
            T=from_wxyz(p)
            B=T@T_tool_body
            use=margins_at(q,geom,links,offset,bias,jaws,tree,limits)
            palm=min(point_distance(tree,T,*shape,ceiling=.035) for shape in OPEN[:3])*1000.
            bg=point_distance(tree,B,BODY_LO,BODY_HI,ceiling=.035)*1000.
            if old_body_gap is None:
                old_body_gap=bg
            body_vertices=np.array(np.meshgrid(*zip(BODY_LO,BODY_HI),indexing='ij')).reshape(3,-1).T
            lowest=float((body_vertices@B[:3,:3].T+B[:3,3])[:,2].min())
            floor_gap=(lowest-floor)*1000.
            allowed_departure=depart and bg>=old_body_gap-.5 and floor_gap>=6.
            if (use[1]<22. or use[2]<5. or sigma<.083 or cond>13.2
                    or palm<5. or (bg<8. and not allowed_departure) or floor_gap<6.):
                return None,(i,np.round([palm,bg,use[1],use[2],floor_gap],2).tolist(),float(sigma),float(cond))
            minima=np.minimum(minima,[palm,bg,use[1],use[2],floor_gap])
            max_condition=max(max_condition,cond)
            if depart:
                old_body_gap=max(bg,old_body_gap)
        return dict(goal=np.asarray(b).tolist(),q=q.tolist(),minimum_margins_mm=minima.tolist(),
                    max_jacobian_condition=max_condition),None

    axis=body[:3,2]
    rot_axis=np.cross(axis,-UP)
    rot_axis/=np.linalg.norm(rot_axis)
    full=float(np.rad2deg(np.arccos(np.clip(axis@(-UP),-1.,1.))))
    attempts=[]
    picked=None
    for back in (.033,.047,.061):
        retreat=start.copy()
        retreat[0]-=back
        first,why=check(start,retreat,q0,depart=True)
        if first is None:
            attempts.append(('retreat',back,why))
            continue
        for z in (.218,.242,.264):
            raised=retreat.copy()
            raised[2]=z
            lift,why=check(retreat,raised,first['q'])
            if lift is None:
                attempts.append(('lift',z,why))
                continue
            for shift in (.145,.105,.185,0.):
                left=raised.copy()
                left[1]+=shift
                lateral,why=check(raised,left,lift['q'])
                if lateral is None:
                    attempts.append(('lateral',shift,why))
                    continue
                for angle in (full,full-10.,full-22.):
                    down=from_wxyz(left)
                    down[:3,:3]=Rotation.from_rotvec(np.deg2rad(angle)*rot_axis).as_matrix()@down[:3,:3]
                    tilted=pose(down)
                    turn,why=check(left,tilted,lateral['q'])
                    if turn is None:
                        attempts.append(('turn',angle,why))
                        continue
                    picked=dict(stages=[dict(first,name='retreat',speed=.008),dict(lift,name='raise',speed=.012),
                                        dict(lateral,name='left_overhead',speed=.011),dict(turn,name='nose_down',speed=.006)],
                                left_move_mm=shift*1000.,rotation_deg=angle,fully_vertical=angle==full)
                    break
                if picked:
                    break
            if picked:
                break
        if picked:
            break
    plan=dict(start=start.tolist(),q0=q0.tolist(),selected=picked,attempts=attempts,
              measured_floor_world_mm=floor*1000.,T_tcp_battery=T_tool_body.tolist(),limits=read(LIMITS))
    return plan,check,geom,limits


def execute(arm,plan,check,geom,limits,out):
    robot=arm.robot
    controller=plan['limits']
    spec=spec_from_file_location('runner',ARCHIVE/'20261203T105700.291854Z/take_side_photo.py')
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=held
    runner.GATE_POSITION=.0008
    runner.GATE_ANGLE=.010
    cfg=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.075,max_linear_m_s2=.022,
                max_force_change_n=controller['force_change_stop_n'],
                contact_wrench_limit_n_nm=[controller['absolute_axis_force_stop_n']]*3+
                                           [controller['absolute_axis_torque_stop_nm']]*3)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    reference=HELD/'final/rgb/002.png'
    gray=cv2.imread(str(reference),cv2.IMREAD_GRAYSCALE)
    with (out/'motion_events.jsonl').open('x',buffering=1) as log_file:
        def log(event,**fields):
            log_file.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**fields),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,fields,flush=True)
        with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
            if camera.metadata['serial']!=SERIAL:
                raise RuntimeError('Unexpected wrist camera')
            fresh=verify_camera(reference,camera,out)
            hold=held(port,reconnect_idle=True)
            baseline=runner.baseline(robot,Mode.IDLE,np.asarray(plan['start']),port)
            peak=np.zeros(4)
            log('preflight',jaw=hold,image_agreement=fresh,wrench=baseline.tolist())
            try:
                with CameraStream(camera,GripVision(gray)) as images:
                    images.track=True
                    expire=time.monotonic()+2.
                    while images.measure is None and time.monotonic()<expire:
                        time.sleep(.02)
                    images.healthy()
                    if images.measure is None:
                        raise RuntimeError('Cannot track the battery relative to the wrist')
                    zero=images.measure[1]
                    def guard(r,mode):
                        state=robot_sample(r,mode)
                        q=np.asarray(r.states().q)
                        sigma,cond=jacobian_metrics(q,geom)
                        w=state['wrench']
                        d=w-baseline
                        current=np.array([max(abs(w[:3])),np.linalg.norm(d[:3]),max(abs(w[3:])),np.linalg.norm(d[3:])])
                        np.maximum(peak,current,out=peak)
                        cap=[controller[name] for name in ('absolute_axis_force_stop_n','force_change_stop_n',
                                                          'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
                        if any(a>=b for a,b in zip(current,cap)) or sigma<.079 or cond>14. or min(np.minimum(q-limits[0],limits[1]-q))<np.deg2rad(4.7):
                            raise RuntimeError('Wrench or joint protection for the held battery')
                        images.healthy()
                        measure=images.measure
                        if measure is None or time.monotonic_ns()-measure[0]>750_000_000:
                            raise RuntimeError('Battery monitoring was interrupted')
                        if np.linalg.norm(measure[1][:2]-zero[:2])>4.5:
                            raise RuntimeError('Battery shifted relative to the held reference')
                        return state
                    runner.robot_sample=guard
                    for leg in plan['selected']['stages']:
                        before=guard(robot,Mode.IDLE)['tcp_pose_m_wxyz']
                        goal=np.asarray(leg['goal'])
                        current,why=check(before,goal,np.asarray(robot.states().q),depart=leg['name']=='retreat')
                        if not current:
                            raise RuntimeError(f'Current pose failed recheck for {leg["name"]}: {why}')
                        held(port,reconnect_idle=True)
                        runner.LINEAR_SPEED=leg['speed']
                        with motion_mode(robot,Mode,True,cfg,log) as mode:
                            robot.SetNullSpacePosture(list(robot.states().q))
                            robot.SetNullSpaceObjectives(0.,0.,1.)
                            runner.execute(robot,before,goal,leg['name'],baseline,cfg,port,log)
                    final=guard(robot,Mode.IDLE)
                    grip=held(port,reconnect_idle=True)
                result=dict(stopped=robot.stopped(),mode=robot.mode().name,tcp=final['tcp_pose_m_wxyz'].tolist(),
                            q=list(robot.states().q),jaw=grip,peak_guard_values=peak.tolist(),
                            selected=plan['selected'],release_commands=0)
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                save_snapshot(camera,out,robot=arm,timeout_s=12)
                log('board_preview',**result)
            except BaseException as ex:
                details=dict(detail=str(ex))
                if robot.stopped() and robot.mode()==Mode.IDLE:
                    details['tcp']=list(robot.states().tcp_pose)
                    details['jaw']=read_status_registers(port,9)
                log('aborted',**details)
                raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,check,g,l=make_plan(arm)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('ROUTE',plan['selected'],'rejections',len(plan['attempts']),flush=True)
    if args.execute and plan['selected']:
        execute(arm,plan,check,g,l,out)
