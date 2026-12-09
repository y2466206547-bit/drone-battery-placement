"""Read the operator-reset Air 3S scene before any new commands."""
from contextlib import closing
import json
from pathlib import Path
import time

from flexivrdk import Mode
import numpy as np

from policy.deployment.live_approach import robot_sample
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import read_status_registers,serial_port
from teaching.record import new_directory

ROOT=Path('/tmp/air3s-reset80-scene-20261208')
if __name__=='__main__':
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    rob=arm.robot
    sample=robot_sample(rob,Mode.IDLE)
    if not rob.stopped():
        raise RuntimeError('Robot is not stopped at the operator reset')
    with serial_port('/dev/ttyUSB0') as port:
        for i in range(6):
            jaw=read_status_registers(port,9)
            if jaw['gFLT']=='0x00':
                break
            time.sleep(.05)
    info=dict(robot_after=arm.read(),gripper=jaw,camera_serial='CV28460000FJ',stopped=rob.stopped(),
              current_wrench=sample['wrench'].tolist())
    info['robot_after']['tool']=arm.metadata['tool_readback']
    info['robot_after']['q_rad']=list(rob.states().q)
    print('READBACK',json.dumps(info,ensure_ascii=False),flush=True)
    check_camera()
    with closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as cam:
        if cam.metadata['serial']!=info['camera_serial']:
            raise RuntimeError('Unexpected camera')
        out=new_directory(ROOT)
        print('OUTPUT',out.resolve(),flush=True)
        (out/'device_readback.json').write_text(json.dumps(info,indent=2)+'\n')
        save_snapshot(cam,out,robot=arm,timeout_s=12)
