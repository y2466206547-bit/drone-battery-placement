"""Plan and run open-jaw alignment to the newly positioned Air 3S battery bay."""
import argparse
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import signal
import time

import cv2
from flexivrdk import Mode, Model
import numpy as np
from scipy.linalg import null_space
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from air3s_prepare_for_guided_insertion_plan import observe, reserve, tool_parts
from policy.deployment.hand_eye import from_wxyz, inverse, require_horizontal_guide_alignment
from policy.deployment.live_approach import motion_mode, robot_sample
from policy.deployment.pick_place import TaskConfig, differences, within
from teaching.camera_snapshot import PROFILE, check_camera, save_snapshot
from teaching.check_table_depth import NativeDepthRegion, camera_model, plane_summary, rays_for_pixels
from teaching.devices import Flexiv, Orbbec
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

ROOT = Path('..')
ARCHIVE = ROOT/'real_robot_data/commissioning'
CAPTURE = Path('/tmp/air3s-live-scene-20261204/20261208T032457.298339Z')
PLAN = Path('/tmp/air3s_new_station_align_20261208.json')
OUT = Path('/tmp/air3s-new-station-align-20261208')
HAND_EYE = ROOT/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
MOUNTED_SIDE = ARCHIVE/'20261207T114632.160249Z/first_mounted_latch_world_measurement.json'
REFERENCE_HEADING = ARCHIVE/'20261207T141125.405810Z/plan.json'
REFERENCE_CAPTURE = ARCHIVE/'20261207T141001.854754Z'
LIMITS = ROOT/'model_based/air3s/visual_pregrasp_limits.json'
RESOURCE = ROOT/'drone-battery-placement/git_flexiv_control/third_party/flexiv_rdk/resources'
UP = np.array([0.,0.,1.])

def read(path):
    return json.loads(path.read_text())

def records(folder):
    return list(map(json.loads,(folder/'camera.jsonl').read_text().splitlines()))

def infer(folder, landmarks, hand, power=None, tail_roi=None):
    camera = read(folder/'manifest.json')['devices']['camera']
    rgb = camera_model(camera['rgb'])
    landmark_roi = [NativeDepthRegion(camera,rgb,(x-5,y-5,11,11)) for x,y in landmarks]
    rays = rays_for_pixels(landmarks,rgb)
    rows = []
    if power is not None:
        plane_roi = NativeDepthRegion(camera,rgb,tail_roi)
        tail_rays = rays_for_pixels(power,rgb)
    for row in records(folder):
        depth = cv2.imread(str(folder/row['depth_file']),-1)*row['depth_mm_per_unit']
        ranges = []
        for region in landmark_roi:
            z = region.points(depth)[0][:,2]
            z = z[(z>145)&(z<530)]
            if len(z)<10:
                raise RuntimeError('Insufficient native depth on an airframe feature')
            ranges.append(np.median(z))
        T = from_wxyz(row['tcp_pose_m_wxyz'])@hand
        p = rays*np.array(ranges)[:,None]*.001
        landmarks_world = p@T[:3,:3].T+T[:3,3]
        rear = landmarks_world[:2].mean(axis=0)
        motor = landmarks_world[2:].mean(axis=0)
        direction = motor-rear
        sample = dict(rear=rear.tolist(),motor=motor.tolist(),
                      yaw_deg=float(np.rad2deg(np.arctan2(direction[1],direction[0]))))
        if power is not None:
            model=plane_summary(plane_roi.points(depth)[0])
            if model is None or model['fraction_within_3mm']<.73:
                raise RuntimeError('Depth on the visible battery tail is inconsistent')
            normal=np.asarray(model['normal_color'])
            scale=(model['optical_axis_z_mm']*normal[2])/(tail_rays@normal)
            p=tail_rays*scale[:,None]*.001
            sample['tail_world']=(p@T[:3,:3].T+T[:3,3]).tolist()
        rows.append(sample)
    return rows

def body_geometry(hand):
    # The measured front/rear centroids are repeatable but biased by the shell shape.
    fixed_model = infer(REFERENCE_CAPTURE,[(285,332),(382,331),(175,326),(471,327)],hand)
    fresh = infer(CAPTURE,[(169,325),(253,324),(101,324),(379,316)],hand,
                  power=[(191,367),(205,367)],tail_roi=(183,357,60,27))
    centerline_bias = np.median([m['yaw_deg'] for m in fixed_model])
    recent = np.median([m['yaw_deg'] for m in fresh])
    surveyed_axis = np.array(read(REFERENCE_HEADING)['guide']['guide_forward_world'])
    f = Rotation.from_euler('z',recent-centerline_bias,degrees=True).apply(surveyed_axis)
    rear = np.median([m['rear'] for m in fresh],axis=0)
    tail = np.median([m['tail_world'] for m in fresh],axis=0)
    side_measure = read(MOUNTED_SIDE)['frames']
    button_to_press_mm = np.median([m['visible_press']['world_mm'][2]-m['tail_power']['world_mm'][2]
                                    for m in side_measure])
    goal_z = tail[0,2]+button_to_press_mm*.001
    return dict(guide_forward_world=f.tolist(),guide_datum_world_m=rear.tolist(),
                tail_button_world_m=tail[0].tolist(),tail_center_world_m=tail[1].tolist(),
                button_to_press_mm=float(button_to_press_mm),approach_height_m=float(goal_z),
                source_frames=fresh,calibrated_centerline_heading_bias_deg=float(centerline_bias))

def ordinary_start(device,capture=None):
    capture=CAPTURE if capture is None else capture
    robot=device.robot
    s=robot_sample(robot,Mode.IDLE)
    jaw_reference=read(capture/'device_readback.json')
    ref=jaw_reference['robot_after']
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or device.metadata['tool_readback']!=ref['tool']
            or not within(s['tcp_pose_m_wxyz'],np.array(ref['tcp_pose_m_wxyz']),.0006,.007)
            or np.max(abs(np.asarray(robot.states().q)-ref['q_rad']))>np.deg2rad(.22)):
        raise RuntimeError('Arm or tool state differs from the measured start')
    return s['tcp_pose_m_wxyz'],np.asarray(robot.states().q)

def plan(device,hand,limits):
    robot=device.robot
    start,q0=ordinary_start(device)
    geom=body_geometry(hand)
    f=np.asarray(geom['guide_forward_world'])
    datum=np.asarray(geom['guide_datum_world_m'])
    side=np.cross(UP,f)
    heading=Rotation.from_matrix(np.column_stack((side,UP,f))).as_quat()[[3,0,1,2]]
    tail=np.asarray(geom['tail_center_world_m'])
    # Place the configured TCP 115 mm outside the tail plane, on the observed bay axis.
    standoff=.115
    landing=datum+((tail-datum)@f-standoff)*f
    landing[2]=geom['approach_height_m']
    goal=np.r_[landing,heading]
    fit=require_horizontal_guide_alignment(goal,geom,limits)
    if np.linalg.norm(start[:3]-goal[:3])>.115 or abs(landing[2]-start[2])>.018:
        raise RuntimeError('Observed geometry is outside this open-jaw repositioning envelope')

    robot_model=Model(robot)
    joint_limits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    model,links=load_geometry(RESOURCE)
    flange_tcp=from_wxyz(device.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    model_to_world=from_wxyz(start)@inverse(forward(q0,model)[-1]@flange_tcp)
    if np.linalg.norm(model_to_world[:3,3])>.008:
        raise RuntimeError('Flexiv collision model disagrees with measured TCP')
    cloud=observe(CAPTURE,hand)
    # Include the near tabletop fitted from visible work-plane points at the rear.
    table=cloud[(cloud[:,2]>-.025)&(cloud[:,2]<.025)&(abs(cloud[:,1]-start[1])<.26)]
    board=None
    if len(table)>100:
        plane=plane_summary(table*1000.)
        if plane and plane['fraction_within_3mm']>.6 and plane['normal_color'][2]>.99:
            board=plane['optical_axis_z_mm']*.001
    if board is not None:
        x,y=np.meshgrid(np.arange(start[0]-.24,start[0]+.23,.012),
                        np.arange(start[1]-.26,start[1]+.37,.012))
        board_points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,board)))
        cloud=np.vstack((cloud,board_points))
    tree=cKDTree(cloud)

    def margins_at(q):
        frames=[model_to_world@link for link in forward(q,model)]
        tool=frames[-1]@flange_tcp
        margins=(min(point_distance(tree,tool,*part) for part in tool_parts)*1000.,
                 min(point_distance(tree,frame,*part) for frame,part in zip(frames,links))*1000.,
                 reserve(q,joint_limits))
        return margins,tool

    def check(waypoints):
        q=q0.copy()
        prev=start
        mins=np.full(3,np.inf)
        for i,target in enumerate(waypoints):
            N=max(3,int(np.ceil(np.linalg.norm(target[:3]-prev[:3])/.004)))
            for j,u in enumerate(np.linspace(0.,1.,N)):
                p=prev+u*(target-prev)
                p[3:]/=np.linalg.norm(p[3:])
                if i or j:
                    ok,solution=robot_model.reachable(p.tolist(),q.tolist(),False)
                    if not ok or np.max(abs(q-np.asarray(solution)))>np.deg2rad(3.5):
                        return None,f'IK branch fails on segment {i+1} at {u:.2f}'
                    q=np.asarray(solution)
                margins,_=margins_at(q)
                mins=np.minimum(mins,margins)
                if margins[0]<12. or margins[1]<22. or margins[2]<5.:
                    return None,f'Clearance or joint margin {np.round(margins,2)} at segment {i+1}, fraction {u:.2f}'
            prev=target
        return mins.tolist(),None

    trials=[]
    choices=[('direct',[goal])]
    for back,lift in ((.025,.0),(.025,.025),(.04,.04)):
        retreat=start.copy()
        retreat[:3]-=back*f
        elevated=retreat.copy()
        elevated[2]+=lift
        crossover=goal.copy()
        crossover[:3]-=.016*f
        crossover[2]=max(goal[2]+lift,elevated[2])
        legs=[retreat]
        if lift:
            legs.append(elevated)
        legs.extend((crossover,goal))
        choices.append((f'retreat_{back*1000:.0f}_lift_{lift*1000:.0f}',legs))
    description=dict(capture=str(CAPTURE),start_tcp=start.tolist(),start_q=q0.tolist(),target=goal.tolist(),
                     geometry=geom,planned_alignment=fit,standoff_mm=115.,trials=trials,table_plane_z_m=board)
    for label,route in choices:
        margins,cause=check(route)
        trials.append(dict(label=label,result=cause or 'passed',margins=margins))
        if margins:
            return dict(description,route=[p.tolist() for p in route],margins=margins,
                        motion_space='cartesian')

    # Seek a different redundant configuration at the same vision-derived TCP pose.
    last=q0.copy()
    for fraction in np.linspace(0.,1.,25)[1:]:
        pose=start+fraction*(goal-start)
        pose[3:]/=np.linalg.norm(pose[3:])
        ok,solution=robot_model.reachable(pose.tolist(),last.tolist(),False)
        if not ok:
            raise RuntimeError(f'No IK for the observation-based target {trials}')
        last=np.asarray(solution)
    best=last
    for _ in range(22):
        robot_model.Update(best.tolist(),[0.]*7)
        direction=null_space(robot_model.J('tool'))[:,0]
        nearby=[]
        for sign in (-1.,1.):
            seed=best+sign*np.deg2rad(.9)*direction
            ok,solution=robot_model.reachable(goal.tolist(),seed.tolist(),False)
            if ok:
                nearby.append(np.asarray(solution))
        if not nearby:
            break
        candidate=max(nearby,key=lambda q:reserve(q,joint_limits))
        if reserve(candidate,joint_limits)<=reserve(best,joint_limits)+.04:
            break
        best=candidate
        if reserve(best,joint_limits)>9.:
            break
    delta=best-q0
    if np.max(abs(delta))>np.deg2rad(19.):
        raise RuntimeError(f'Redundant configuration requires more sweep than this alignment: {np.rad2deg(delta)}')
    mins=np.full(3,np.inf)
    corridor_error=0.
    for u in np.linspace(0.,1.,65):
        gaps,tool=margins_at(q0+u*delta)
        mins=np.minimum(mins,gaps)
        deviation=np.linalg.norm(tool[:3,3]-(start[:3]+u*(goal[:3]-start[:3])))
        corridor_error=max(corridor_error,float(deviation))
    if min(mins-[12.,22.,5.])<0. or corridor_error>.014:
        raise RuntimeError(f'Checked joint route insufficient: gaps {mins}, TCP corridor {corridor_error}, {trials}')
    trials.append(dict(label='alternate_joint_configuration',result='passed',margins=mins.tolist()))
    return dict(description,joint_target=best.tolist(),margins=mins.tolist(),
                checked_tcp_model_corridor_mm=corridor_error*1000.,motion_space='joint')

def agreement(camera,reference_picture,roi):
    x,y,w,h=roi
    mask=np.s_[y:y+h,x:x+w]
    baseline=cv2.imread(str(reference_picture),cv2.IMREAD_GRAYSCALE)[mask]
    deadline=time.monotonic()+3.
    warm=time.monotonic()+1.
    count=0
    for_scores=[]
    while time.monotonic()<deadline:
        frame=camera.read()
        if frame is None or time.monotonic()<warm:
            continue
        gray=cv2.cvtColor(frame['rgb_image'],cv2.COLOR_BGR2GRAY)
        score=float(cv2.matchTemplate(gray[mask],baseline,cv2.TM_CCOEFF_NORMED)[0,0])
        for_scores.append(score)
        count=count+1 if score>.92 else 0
        if count==3:
            return for_scores[-3:]
    raise RuntimeError(f'Drone or viewpoint changed before execution, scores {for_scores[-3:]}')

def move_joint_alignment(robot,start,start_q,target_q,target_pose,guard,port,log,model_corridor_m):
    """Track a checked straight joint-space path at low speed."""
    mode=Mode.NRT_JOINT_POSITION
    delta=target_q-start_q
    duration=max(1.,float(np.max(abs(delta))/.032),float(np.linalg.norm(target_pose[:3]-start[:3])/.005))
    speeds=np.maximum(abs(delta)/duration,.0002)
    acceleration=np.maximum(speeds*2.5,.0008)
    try:
        robot.SwitchMode(mode)
        s=guard(robot,mode)
        if not within(s['tcp_pose_m_wxyz'],start,.00065,.007):
            raise RuntimeError('Joint alignment start moved after preflight')
        open_status(port)
        robot.SendJointPosition(target_q.tolist(),[0.]*7,[0.]*7,speeds.tolist(),acceleration.tolist())
        log('joint_target',q_deg=np.rad2deg(target_q).tolist(),target_tcp=target_pose.tolist(),duration_s=duration)
        deadline=time.monotonic()+duration+6.
        next_jaw=0.
        stationary=0
        while time.monotonic()<deadline:
            s=guard(robot,mode)
            q=np.asarray(robot.states().q)
            now=time.monotonic()
            u=np.clip((q-start_q)@delta/(delta@delta),0.,1.)
            error=float(np.rad2deg(np.max(abs(q-start_q-u*delta))))
            expected=start[:3]+u*(target_pose[:3]-start[:3])
            distance=float(np.linalg.norm(s['tcp_pose_m_wxyz'][:3]-expected))
            log('feedback',tcp=s['tcp_pose_m_wxyz'].tolist(),wrench_world=s['wrench'].tolist(),
                joint_line_error_deg=error,tcp_reference_error_mm=distance*1000.)
            if error>.46 or distance>model_corridor_m+.0055:
                raise RuntimeError(f'Alignment left the checked sweep ({error:.2f} deg, {distance*1000.:.1f} mm)')
            if now>=next_jaw:
                open_status(port)
                next_jaw=now+.15
            settled=(np.max(abs(q-target_q))<np.deg2rad(.10)
                    and np.linalg.norm(s['tcp_vel'][:3])<.001
                    and np.linalg.norm(s['tcp_vel'][3:])<.015
                    and within(s['tcp_pose_m_wxyz'],target_pose,.0011,.008))
            stationary=stationary+1 if settled else 0
            if stationary>=6:
                return
            time.sleep(.025)
        raise TimeoutError('Alignment did not settle in the target tolerance')
    finally:
        robot.Stop()
        deadline=time.monotonic()+2.
        while robot.connected() and (not robot.stopped() or robot.mode()!=Mode.IDLE) and time.monotonic()<deadline:
            time.sleep(.025)
        if not robot.connected() or not robot.stopped() or robot.mode()!=Mode.IDLE:
            raise RuntimeError('Unable to confirm stationary IDLE')
        log('stop_confirmed',pose=list(robot.states().tcp_pose))



def execute(device,plan_data,limits):
    robot=device.robot
    start,q0=ordinary_start(device)
    if not within(start,np.asarray(plan_data['start_tcp']),.0006,.007) or np.max(abs(q0-plan_data['start_q']))>np.deg2rad(.22):
        raise RuntimeError('Start changed since the motion plan')
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.LINEAR_SPEED=.005
    runner.GATE_POSITION=.0009
    runner.GATE_ANGLE=.009
    def guard_jaws(port, *, reconnect_idle=False):
        return open_status(port,startup=reconnect_idle)

    runner.guard_jaws=guard_jaws
    # Both baseline and this command use the project stop thresholds.
    config=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.065,
                   max_force_change_n=limits['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                               [limits['absolute_axis_torque_stop_nm']]*3)
    qlimits=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,runner.interrupted)
    check_camera()
    folder=new_directory(OUT)
    print('OUTPUT',folder,flush=True)
    (folder/'plan.json').write_text(json.dumps(plan_data,indent=2)+'\n')
    with (folder/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**data):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,data.get('detail',data.get('segment','')),flush=True)
        try:
            with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                if camera.metadata['serial']!=read(CAPTURE/'device_readback.json')['camera_serial']:
                    raise RuntimeError('Unexpected wrist camera')
                score=agreement(camera,CAPTURE/'rgb/002.png',plan_data.get('verification_roi',(144,286,126,104)))
                baseline=runner.baseline(robot,Mode.IDLE,start,port)
                log('preflight',same_scene_scores=score,gripper=open_status(port),baseline_world=baseline.tolist(),limits=limits)

                def guard(arm,mode):
                    s=robot_sample(arm,mode)
                    f,t=s['wrench'][:3],s['wrench'][3:]
                    if (np.max(abs(f))>=limits['absolute_axis_force_stop_n']
                        or np.linalg.norm(f-baseline[:3])>=limits['force_change_stop_n']
                        or np.max(abs(t))>=limits['absolute_axis_torque_stop_nm']
                        or np.linalg.norm(t-baseline[3:])>=limits['torque_change_stop_nm']):
                        raise RuntimeError('Configured contact wrench limit reached')
                    if reserve(np.asarray(arm.states().q),qlimits)<4.5:
                        raise RuntimeError('Joint margin left the planned range')
                    return s

                runner.robot_sample=guard
                if plan_data['motion_space']=='joint':
                    move_joint_alignment(robot,start,q0,np.asarray(plan_data['joint_target']),
                                         np.asarray(plan_data['target']),guard,port,log,
                                         plan_data['checked_tcp_model_corridor_mm']*.001)
                else:
                    with motion_mode(robot,Mode,True,config,log) as mode:
                        robot.SetNullSpacePosture(np.asarray(robot.states().q).tolist())
                        robot.SetNullSpaceObjectives(0.,0.,1.)
                        previous=start
                        for i,target in enumerate(plan_data['route'],1):
                            runner.execute(robot,previous,np.asarray(target),f'alignment_{i}',baseline,config,port,log)
                            previous=np.asarray(target)
                s=guard(robot,Mode.IDLE)
                pose=s['tcp_pose_m_wxyz']
                fit=require_horizontal_guide_alignment(pose,plan_data['geometry'],limits)
                data=dict(tcp=pose.tolist(),q_rad=list(robot.states().q),gripper=open_status(port),
                          bay_alignment=fit,distance_from_measured_tail_plane_mm=float(
                              (np.asarray(plan_data['geometry']['tail_center_world_m'])-pose[:3])@
                              np.asarray(plan_data['geometry']['guide_forward_world'])*1000.),
                          robot_mode=robot.mode().name)
                (folder/'result.json').write_text(json.dumps(data,indent=2)+'\n')
                save_snapshot(camera,folder,robot=device)
                log('finished',**data)
        except BaseException as e:
            log('aborted',detail=str(e))
            raise

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--move',action='store_true')
    args=cli.parse_args()
    limits=read(LIMITS)
    device=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    if args.move:
        execute(device,read(PLAN),limits)
    else:
        hand=np.asarray(read(HAND_EYE)['T_camera_to_gripper'])
        result=plan(device,hand,limits)
        PLAN.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    main()
