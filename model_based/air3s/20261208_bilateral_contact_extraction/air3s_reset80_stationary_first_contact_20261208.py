"""Make a staged stationary closure and hold for the operator to inspect."""
from contextlib import closing
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
from flexivrdk import Mode
import numpy as np

from air3s_modelbased_adjust_a2_20261207 import open_status
from air3s_new_station_align_20261208 import LIMITS,read
from air3s_regrasp_right_oblique_20261208 import HD,SERIAL,verify_camera
from policy.deployment.live_approach import robot_sample
from policy.deployment.pick_place import within
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,Robotiq,ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

REFERENCE=Path('/tmp/air3s-reset80-operator-final-height-20261208/20261208T084708.052637Z')
OUT=Path('/tmp/air3s-reset80-stationary-first-contact-20261208')
STEPS=(24,40,55,67,79,90,100,108,112)


def wait_close(jaw,target,check,log):
    deadline=time.monotonic()+3.
    while time.monotonic()<deadline:
        check()
        state=jaw.read()
        if not ready_gripper(state):
            raise RuntimeError(f'Gripper fault while closing: {state}')
        if state['requested_position_raw']==target:
            if state['gOBJ']==2 or (state['gOBJ']==3 and abs(state['position_raw']-target)<=1):
                return state
        time.sleep(.025)
    log('closure_ack_timeout',target=target)
    raise TimeoutError('Gripper did not settle at the commanded opening')


def main():
    out=new_directory(OUT)
    print('OUTPUT',out.resolve(),flush=True)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    robot=arm.robot
    reference=read(REFERENCE/'result.json')
    expected=np.asarray(reference['tcp'])
    base=np.median([robot_sample(robot,Mode.IDLE)['wrench'] for _ in range(7)],axis=0)
    bounds=read(LIMITS)
    thresholds=[bounds[k] for k in ('absolute_axis_force_stop_n','force_change_stop_n',
                                   'absolute_axis_torque_stop_nm','torque_change_stop_nm')]
    check_camera()
    with (out/'contact_events.jsonl').open('x',buffering=1) as stream:
        def log(event,**data):
            print(event,data,flush=True)
            stream.write(json.dumps(dict(event=event,t_ns=time.monotonic_ns(),**data))+'\n')

        peak=np.zeros(4)
        def check():
            current=robot_sample(robot,Mode.IDLE)
            if not robot.stopped() or robot.busy() or not within(current['tcp_pose_m_wxyz'],expected,.00055,.0065):
                raise RuntimeError('Robot changed before or during the stationary jaw test')
            w=current['wrench']
            delta=w-base
            values=[max(abs(w[:3])),np.linalg.norm(delta[:3]),max(abs(w[3:])),np.linalg.norm(delta[3:])]
            np.maximum(peak,values,out=peak)
            if any(v>=cap for v,cap in zip(values,thresholds)):
                raise RuntimeError('Force or torque protection reached while closing')
            return current

        with serial_port('/dev/ttyUSB0') as fd,closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
            if camera.metadata['serial']!=SERIAL:
                raise RuntimeError('Unexpected camera serial')
            check()
            match=verify_camera(REFERENCE/'rgb/002.png',camera,out)
            if not match:
                raise RuntimeError('Fresh camera frames did not confirm the current battery')
            start=open_status(fd,startup=True)
            jaw=Robotiq(fd,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',
                        gripper_speed=0,gripper_force=0,open_position=0,close_position=STEPS[-1]))
            log('preflight',image_agreement=match,gripper=start,pose=expected.tolist(),controller_limits=bounds)
            written=False
            try:
                for target in STEPS:
                    check()
                    jaw.command('close',target,deadline_ns=time.monotonic_ns()+500_000_000)
                    written=True
                    state=wait_close(jaw,target,check,log)
                    log('closure_state',target_raw=target,gripper=state)
                    if state['gOBJ']==2:
                        break
                    latest=camera.read()
                    if latest is not None:
                        cv2.imwrite(str(out/f'after_target_{target:03d}.jpg'),latest['rgb_image'])
                settled=check()
                result=dict(tcp=settled['tcp_pose_m_wxyz'].tolist(),mode=robot.mode().name,stopped=robot.stopped(),
                            jaw=state,raw_speed=0,raw_force=0,arm_motion_commands=0,
                            contact_detected=state['gOBJ']==2,peak_guard_values=peak.tolist(),
                            physical_fit_confirmed=False)
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                log('stopped_for_operator',**result)
                save_snapshot(camera,out,robot=arm,timeout_s=12)
            except BaseException as exc:
                if written and not (out/'result.json').exists():
                    try:
                        now=jaw.read()
                        if ready_gripper(now) and now['gOBJ']==0:
                            jaw.command('close',now['position_raw'],deadline_ns=time.monotonic_ns()+500_000_000)
                    finally:
                        log('interrupted',detail=str(exc))
                raise


if __name__=='__main__':
    main()
