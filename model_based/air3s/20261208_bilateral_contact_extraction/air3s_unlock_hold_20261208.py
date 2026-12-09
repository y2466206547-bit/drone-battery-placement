"""Use the current bilateral lock geometry to approach and squeeze, then hold."""
import argparse
from contextlib import closing
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import signal
from types import SimpleNamespace
import time

import cv2
from flexivrdk import Mode
import numpy as np

import air3s_modelbased_bilateral_repeat_plan_20261208 as planner
from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_modelbased_bilateral_repeat_20261208 import image_agreement
from air3s_prepare_for_guided_insertion_plan import reserve
from policy.deployment.live_approach import motion_mode,robot_sample
from policy.deployment.pick_place import TaskConfig,within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,Robotiq,ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

OUT=Path('/tmp/air3s-modelbased-unlock-hold-20261208')


def execute(arm, plan, capture):
    robot=arm.robot
    start=np.array(plan['start_tcp'])
    goal=np.array(plan['route'][0]['goal'])
    limits=planner.read(planner.LIMITS)
    joints=np.asarray(robot.info().q_min),np.asarray(robot.info().q_max)
    source=planner.ARCHIVE/'20261203T105700.291854Z/take_side_photo.py'
    spec=spec_from_file_location('motion_runner',source)
    runner=module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.guard_jaws=lambda port,reconnect_idle=False:open_status(port,startup=reconnect_idle)
    runner.GATE_POSITION=.00075
    runner.GATE_ANGLE=.008
    runner.LINEAR_SPEED=.005
    config=replace(TaskConfig(**planner.read(runner.CONFIG)).motion,max_angular_rad_s=.08,
                   max_force_change_n=limits['force_change_stop_n'],
                   contact_wrench_limit_n_nm=[limits['absolute_axis_force_stop_n']]*3+
                                               [limits['absolute_axis_torque_stop_nm']]*3)
    for signum in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(signum,runner.interrupted)

    check_camera()
    folder=new_directory(OUT)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('OUTPUT',folder,flush=True)
    with (folder/'motion_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**extras):
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**extras),allow_nan=False)+'\n')
            if event!='feedback':
                print(event,extras.get('detail',extras.get('segment','')),flush=True)

        try:
            with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
                if camera.metadata['serial']!=planner.read(capture/'device_readback.json')['camera_serial']:
                    raise RuntimeError('Unexpected wrist camera')
                jaw=Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',gripper_speed=0,
                            gripper_force=0,open_position=0,close_position=plan['grasp_target_raw']))
                actual,q=planner.ordinary_start(arm,capture)
                if not within(actual,start,.0006,.006) or np.max(abs(q-plan['start_q']))>np.deg2rad(.20):
                    raise RuntimeError('Flexiv state changed between current plan and actuation')
                reference=cv2.imread(str(capture/'rgb/002.png'),0)
                until=time.monotonic()+3.
                warm=time.monotonic()+1.35
                consecutive=0
                while time.monotonic()<until:
                    frame=camera.read()
                    if frame is None or time.monotonic()<warm:
                        continue
                    gray=cv2.cvtColor(frame['rgb_image'],cv2.COLOR_BGR2GRAY)
                    scores=[image_agreement(gray,reference,area) for area in
                            ((250,307,411,391),(292,367,373,410),(442,303,496,344))]
                    consecutive=consecutive+1 if min(scores)>.91 else 0
                    if consecutive>=3:
                        break
                else:
                    raise RuntimeError('Battery or workcell changed after taking the planning image')
                baseline=runner.baseline(robot,Mode.IDLE,start,port)
                log('preflight',wrench_world=baseline.tolist(),vision_same_scene=scores,limits=limits)
                peak=np.zeros(4)

                def guard(device,mode):
                    sample=robot_sample(device,mode)
                    force,torque=sample['wrench'][:3],sample['wrench'][3:]
                    values=(np.max(abs(force)),np.linalg.norm(force-baseline[:3]),
                            np.max(abs(torque)),np.linalg.norm(torque-baseline[3:]))
                    np.maximum(peak,values,out=peak)
                    if any(a>=b for a,b in zip(values,
                           (limits['absolute_axis_force_stop_n'],limits['force_change_stop_n'],
                            limits['absolute_axis_torque_stop_nm'],limits['torque_change_stop_nm']))):
                        raise RuntimeError(f'Configured wrench guard reached: {np.round(values,2)}')
                    if reserve(np.asarray(robot.states().q),joints)<4.5:
                        raise RuntimeError('Joint margin below the planned limit')
                    return sample

                issued=False
                with motion_mode(robot,Mode,True,config,log) as mode:
                    robot.SetNullSpacePosture(np.asarray(robot.states().q).tolist())
                    robot.SetNullSpaceObjectives(0.,0.,1.)
                    runner.robot_sample=guard
                    runner.execute(robot,start,goal,'approach',baseline,config,port,log)
                    guard(robot,mode)
                    pre=camera.read()
                    if pre is None:
                        raise RuntimeError('Wrist camera did not supply a current pre-closure view')
                    cv2.imwrite(str(folder/'before_closing.png'),pre['rgb_image'])
                    cv2.imwrite(str(folder/'before_closing_depth.png'),pre['depth_image'])
                    target=plan['grasp_target_raw']
                    try:
                        jaw.command('close',target,deadline_ns=time.monotonic_ns()+500_000_000)
                        issued=True
                        log('close_sent',target_raw=target)
                        until=time.monotonic()+4.5
                        while time.monotonic()<until:
                            guard(robot,mode)
                            state=jaw.read()
                            if not ready_gripper(state):
                                raise RuntimeError(f'Gripper fault while squeezing: {state}')
                            if state['requested_position_raw']==target and state['gOBJ'] in (2,3):
                                break
                            time.sleep(.025)
                        else:
                            raise TimeoutError('Closing did not settle')
                    except BaseException:
                        if issued:
                            current=jaw.read()
                            if ready_gripper(current) and current['gOBJ']==0:
                                jaw.command('close',current['position_raw'],deadline_ns=time.monotonic_ns()+500_000_000)
                        raise
                result=guard(robot,Mode.IDLE)
                state=jaw.read()
                report=dict(state='held_contact' if state['gOBJ']==2 else 'closure_without_detected_contact',
                            gripper=state,robot_tcp=result['tcp_pose_m_wxyz'].tolist(),
                            q_rad=list(robot.states().q),peak_abs_axis_force_n=float(peak[0]),
                            peak_force_change_n=float(peak[1]),peak_abs_axis_torque_nm=float(peak[2]),
                            peak_torque_change_nm=float(peak[3]),pull_command_count=0,release_command_count=0,
                            actual_motion_commands=1,scope='Approach, squeeze and hold. Actual dual-tab release is not inferred from gOBJ alone.')
                (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')
                save_snapshot(camera,folder,robot=arm)
                log('finished',**report)
        except BaseException as exc:
            log('aborted',detail=str(exc))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path)
    args=parser.parse_args()
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    planner.capture=args.capture
    plan=planner.plan(arm)
    print('CHECKED',round(plan['approach_axial_mm'],2),plan['route'][0]['minimum_clearances'],flush=True)
    execute(arm,plan,args.capture)


if __name__=='__main__':
    main()
