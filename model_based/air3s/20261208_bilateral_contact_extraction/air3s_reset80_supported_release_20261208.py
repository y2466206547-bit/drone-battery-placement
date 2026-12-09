"""Release the first grip at a confirmed support, without moving the arm."""
from contextlib import closing
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
from flexivrdk import Mode
import numpy as np

from air3s_new_station_align_20261208 import ARCHIVE,read
from air3s_regrasp_right_oblique_20261208 import verify_camera
from policy.deployment.live_approach import robot_sample
from policy.deployment.pick_place import within
from teaching.camera_snapshot import PROFILE,check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec,Robotiq,ready_gripper
from teaching.probe_robotiq_2f_status import serial_port
from teaching.record import new_directory

PRIOR=ARCHIVE/'20261208T064441.132285Z'
OUT=Path('/tmp/air3s-reset80-supported-release-20261208')


def main():
    device=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    robot=device.robot
    prior=read(PRIOR/'result.json')
    expected=np.asarray(prior['robot_tcp'])
    manifest=read(PRIOR/'manifest.json')
    hold_q=np.asarray(prior['q_rad'])

    def stationary():
        data=robot_sample(robot,Mode.IDLE)
        if (not robot.stopped() or robot.busy() or robot.recovery() or
                not within(data['tcp_pose_m_wxyz'],expected,.0007,.008) or
                np.max(abs(np.asarray(robot.states().q)-hold_q))>np.deg2rad(.25)):
            raise RuntimeError('Arm moved from the held support location')
        return data

    if device.metadata['tool_readback']!=manifest['devices']['robot']['tool_readback']:
        raise RuntimeError('Tool changed after first pull')
    stationary()
    check_camera()
    out=new_directory(OUT)
    print('OUTPUT',out,flush=True)
    with serial_port('/dev/ttyUSB0') as port,closing(Orbbec(PROFILE[2],exact_rgb=PROFILE,exact_depth=PROFILE)) as camera:
        if camera.metadata['serial']!=manifest['devices']['camera']['serial']:
            raise RuntimeError('Unexpected camera')
        jaw=Robotiq(port,SimpleNamespace(gripper_slave=9,gripper_port='/dev/ttyUSB0',gripper_speed=0,
                    gripper_force=0,open_position=0,close_position=154))
        scores=verify_camera(PRIOR/'rgb/002.png',camera,out)
        if not scores:
            raise RuntimeError('No current matching image at the held stop')
        before=out/'before_release'
        before.mkdir()
        save_snapshot(camera,before,robot=device,timeout_s=12)
        until=time.monotonic()+1.15
        while time.monotonic()<until:
            stationary()
            state=jaw.read()
            if (state['requested_position_raw']!=154 or state['gOBJ']!=2 or abs(state['position_raw']-prior['jaw']['position_raw'])>1):
                raise RuntimeError(f'Grip changed before support release: {state}')
            if ready_gripper(state):
                break
            time.sleep(.035)
        else:
            raise RuntimeError('No healthy held response before opening')
        stationary()
        jaw.command('open',0,deadline_ns=time.monotonic_ns()+500_000_000)
        print('OPEN_SENT',flush=True)
        end=time.monotonic()+5.
        readings=[]
        while time.monotonic()<end:
            stationary()
            state=jaw.read()
            healthy=(ready_gripper(state) and state['requested_position_raw']==0 and
                     state['position_raw']<=4 and state['gOBJ']==3)
            readings=[*readings,state] if healthy else []
            if len(readings)==3:
                break
            time.sleep(.03)
        else:
            raise RuntimeError('Did not see three healthy open readbacks')
        s=stationary()
        result={'status':'opened_at_confirmed_support','operator_confirmed_support':True,
                'open_samples':readings,'gripper_samples':readings,'arm_motion_commands':0,
                'reference_scores':scores,'camera_serial':camera.metadata['serial'],
                'robot_after':{'tcp_pose_m_wxyz':s['tcp_pose_m_wxyz'].tolist(),
                               'q_rad':list(robot.states().q),'tool':device.metadata['tool_readback']}}
        (out/'device_readback.json').write_text(json.dumps(result,indent=2)+'\n')
        save_snapshot(camera,out,robot=device,timeout_s=12)
        print('OPEN_VERIFIED',readings[-1]['position_raw'],flush=True)


if __name__=='__main__':
    main()
