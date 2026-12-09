"""Execute a single operator-cleared open-jaw preview at the 80 mm workcell."""
import argparse
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec,spec_from_file_location
import signal
import time
import json
from pathlib import Path

from flexivrdk import Mode,Model
import numpy as np
from scipy.spatial import cKDTree

from air3s_exposed_battery_side_photo_20261208 import margins_at
from air3s_new_station_align_20261208 import ARCHIVE,LIMITS,RESOURCE,read
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_opposite_latch_clearance import forward, load_geometry, point_distance
from air3s_regrasp_closed_pad_screen_20261208 import OPEN
from air3s_bilateral_latch_photo_20261208 import pose
from air3s_reset80_staged_camera_path_20261208 import repeated_photo_cloud
from air3s_regrasp_right_oblique_20261208 import HD,PROFILE,SERIAL,sample_path,verify_camera
from air3s_regrasp_right_recover_20261208 import jacobian_metrics
from policy.deployment.hand_eye import from_wxyz, inverse
from policy.deployment.pick_place import TaskConfig,differences,within
from policy.deployment.live_approach import motion_mode,robot_sample
from teaching.devices import Flexiv,Orbbec
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

REVIEW = Path('/tmp/air3s-reset80-current-clearance-20261208')
OUT = Path('/tmp/air3s-reset80-operator-preview-20261208')
OPEN_MARGIN=1.5
PALM_MARGIN=5.5
ARM_MARGIN=22.
PREVIEW_SPEED=.0013
REFERENCE=Path('../real_robot_data/commissioning/20261208T081217.554433Z')


def fine_samples(start,end):
    rows=sample_path(np.asarray(start),np.asarray(end))
    for i in range(len(rows)-1):
        a,b=rows[i:i+2]
        for point in sample_path(a,b)[:-1]:
            yield point
    yield rows[-1]


def make_plan(arm, out, capture):
    robot = arm.robot
    states = robot.states()
    start = np.asarray(states.tcp_pose)
    q0 = np.asarray(states.q)
    reference = read(capture/'result.json')
    pair = read(Path('../real_robot_data/commissioning/20261208T075253.613042Z/mirror_contact_review.json'))
    if (not robot.stopped() or robot.busy() or robot.recovery()
            or not within(start,np.asarray(reference['tcp']),.00065,.007)
            or max(abs(q0-reference['q']))>np.deg2rad(.27)):
        raise RuntimeError('Robot no longer matches the last observed centred rear pose')
    measured = read(REVIEW / 'review.json')['geometry']
    points = np.load(REVIEW / 'current_cloud.npy')
    latest=repeated_photo_cloud(capture)
    patch=latest[np.all((latest>=[.181,-.724,.022])&(latest<=[.249,-.556,.112]),axis=1)]
    points=np.vstack([points,patch])
    geometry, links = load_geometry(RESOURCE)
    offset = from_wxyz(arm.metadata['tool_readback']['tcp_in_flange_m_wxyz'])
    bias = from_wxyz(start) @ inverse(forward(q0, geometry)[-1] @ offset)
    if np.linalg.norm(bias[:3, 3]) > .008:
        raise RuntimeError('Measured TCP and tool model disagree')
    local = (points - bias[:3, 3]) @ bias[:3, :3]
    pedestal = (np.linalg.norm(local[:, :2], axis=1) <= .080) & (local[:, 2] >= -.003) & (local[:, 2] <= .150)
    tree = cKDTree(points[~pedestal])
    model = Model(robot)
    qlim = np.array(robot.info().q_min), np.array(robot.info().q_max)

    def gaps(p):
        trans = from_wxyz(p)
        return np.array([point_distance(tree, trans, *box) * 1000. for box in OPEN])

    def check_path(a, b, q):
        minima = np.full(4, np.inf)
        condition = 0.
        for i,p in enumerate(fine_samples(a,b)):
            if i:
                reachable, next_q = model.reachable(p.tolist(), q.tolist(), False)
                next_q = np.asarray(next_q)
                if not reachable or max(abs(next_q - q)) > np.deg2rad(4.):
                    return None, ['ik', i]
                q = next_q
            sigma, cond = jacobian_metrics(q, geometry)
            if sigma < .083 or cond > 13.2:
                return None, ['configuration', i, sigma, cond]
            c = gaps(p)
            _, links_gap, reserve = margins_at(q, geometry, links, offset, bias, OPEN, tree, qlim)
            current = np.array([min(c[:3]), min(c[3:]), links_gap, reserve])
            if np.any(current < [PALM_MARGIN, OPEN_MARGIN, ARM_MARGIN, 5.2]):
                return None, ['clearance', i, current.tolist()]
            minima = np.minimum(minima, current)
            condition = max(condition, cond)
        return dict(goal=np.asarray(b).tolist(), q=q.tolist(), minimum_margins_mm=minima[:3].tolist(),
                    joint_reserve_deg=minima[-1], max_jacobian_condition=condition), None

    centre=np.mean([pair['left_measured_world_mm'],pair['right_mirrored_world_mm']],axis=0)*.001
    nominal=np.asarray(read(capture/'route_limits.json')['best_by_kind']['direct']['goal'])
    centre_points=np.asarray([pair['left_measured_world_mm'],pair['right_mirrored_world_mm']])*.001
    selected=None
    rejections=[]
    for setback in (0.,.002,.0035,.0045):
        end=nominal.copy()
        end[:3]-=setback*from_wxyz(nominal)[:3,2]
        distance,angle=differences(start,end)
        T=from_wxyz(end)
        local=(centre_points-end[:3])@T[:3,:3]
        if not .035<=distance<=.047 or angle>.05 or end[0]<=start[0] or end[2]>=start[2]:
            continue
        if max(abs(local[:,2]+.015))>.007 or max(abs(local[:,1]))>.006:
            continue
        selected,rejection=check_path(start,end,q0)
        if selected:
            selected['setback_from_nominal_mm']=setback*1000.
            selected['estimated_contact_points_tool_mm']=(1000.*local).tolist()
            break
        rejections.append(dict(setback_mm=setback*1000.,reason=rejection))
    plan=dict(start=start.tolist(),q0=q0.tolist(),geometry=measured,settings=read(LIMITS),
              measured_contact_centre_world_mm=(1000.*centre).tolist(),
              reference=str(capture/'rgb/002.png'),
              selected=dict(route=[selected],at_grasp_position=True) if selected else None,
              rejections=rejections,operator_clearance_for_open_preview=True,
              geometric_gate_mm=dict(palm=PALM_MARGIN,tip=OPEN_MARGIN,arm=ARM_MARGIN),
              requested_preview_speed_m_s=PREVIEW_SPEED,closure_commands=0)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan, gaps, check_path, geometry, qlim


def execute(arm,p,gaps,check_path,geometry,qlim,out):
    robot=arm.robot
    source=ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.0004
    runner.GATE_ANGLE=.006
    controls=replace(TaskConfig(**read(runner.CONFIG)).motion,max_angular_rad_s=.017,max_linear_m_s2=.008,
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
                anchor=np.asarray(p['start'])
                goal=np.asarray(p['selected']['route'][0]['goal'])
                delta=goal[:3]-anchor[:3]
                denom=float(delta@delta)
                def guard(device,mode):
                    r=robot_sample(device,mode)
                    actual=r['tcp_pose_m_wxyz'][:3]
                    along=float(np.clip((actual-anchor[:3])@delta/denom,0.,1.))
                    deviation=np.linalg.norm(actual-anchor[:3]-along*delta)
                    if deviation>.00055:
                        log('tracking_stop',cross_track_mm=float(deviation*1000.))
                        raise RuntimeError('Open preview departed its checked line')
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
                        runner.LINEAR_SPEED=PREVIEW_SPEED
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--capture',type=Path,default=REFERENCE)
    opts=parser.parse_args()
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    plan,gaps,check_path,geometry,qlim=make_plan(arm,out,opts.capture)
    print('OPEN_ROUTE',plan['selected'],'rejections',len(plan['rejections']),flush=True)
    if opts.execute and plan['selected']:
        execute(arm,plan,gaps,check_path,geometry,qlim,out)
