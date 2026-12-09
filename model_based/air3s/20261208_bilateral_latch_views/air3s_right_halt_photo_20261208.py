from contextlib import closing
from pathlib import Path
import json
import time

from flexivrdk import Mode
import numpy as np

from policy.deployment.live_approach import robot_sample
from teaching.camera_snapshot import check_camera, save_snapshot
from teaching.devices import Flexiv, Orbbec
from teaching.probe_robotiq_2f_status import serial_port,read_status_registers

RUN=Path('/tmp/air3s-bilateral-latches-20261208/20261208T034339.066441Z')

def main():
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    robot=arm.robot
    start=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
    if not robot.stopped():
        raise RuntimeError('Cannot take a paired photograph before the robot has stopped')
    right=RUN/'right'
    right.mkdir(exist_ok=True)
    out=right/'halt_hd'
    out.mkdir()
    print('OUTPUT',out,flush=True)
    samples=[]
    with serial_port('/dev/ttyUSB0') as port:
        jaws=[]
        for _ in range(6):
            jaws.append(read_status_registers(port,9))
            time.sleep(.034)
    for _ in range(35):
        samples.append(robot_sample(robot,Mode.IDLE)['wrench'])
        time.sleep(.025)
    state=dict(robot_after=arm.read(),wrench_world_median=np.median(samples,axis=0).tolist(),
               wrench_world_peak_abs=np.max(abs(np.asarray(samples)),axis=0).tolist(),gripper_samples=jaws,
               stationary=robot.stopped(),motion_command_sent=False)
    (out/'device_readback.json').write_text(json.dumps(state,indent=2)+'\n')
    print('STATIONARY',state['wrench_world_median'],flush=True)
    check_camera()
    p=(1280,800,10)
    with closing(Orbbec(p[2],exact_rgb=p,exact_depth=p)) as camera:
        save_snapshot(camera,out,robot=arm,timeout_s=12)
    finish=robot_sample(robot,Mode.IDLE)['tcp_pose_m_wxyz']
    if np.linalg.norm(finish[:3]-start[:3])>.0002:
        raise RuntimeError('Stop pose shifted while taking the shot')

if __name__=='__main__':
    main()
