"""Save read-only state and a stopped image after the tight-fit preview."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from flexivrdk import Mode
import numpy as np

from air3s_modelbased_adjust_a2_20261207 import open_status
from policy.deployment.live_approach import robot_sample
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port

HD=(1280,800,10)
SERIAL='CV28460000FJ'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    r=arm.robot
    info=robot_sample(r,Mode.IDLE)
    if not r.stopped():
        raise RuntimeError('Robot is moving')
    with serial_port('/dev/ttyUSB0') as fd:
        jaw=open_status(fd,startup=True)
    plan=json.loads((a.folder/'plan.json').read_text())
    pose=info['tcp_pose_m_wxyz']
    shift=1000.*(pose[:3]-np.array(plan['start'][:3]))
    error=1000.*np.linalg.norm(pose[:3]-np.array(plan['selected']['route'][0]['goal'][:3]))
    result=dict(mode=r.mode().name,stopped=r.stopped(),tcp=pose.tolist(),q=list(r.states().q),
                wrench=info['wrench'].tolist(),jaw=jaw,actual_xyz_change_mm=shift.tolist(),
                final_position_error_mm=float(error),control_status='stopped after settling timeout')
    (a.folder/'stop_readback.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
    check_camera()
    with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as cam:
        if cam.metadata['serial']!=SERIAL:
            raise RuntimeError('Unexpected wrist camera')
        save_snapshot(cam,a.folder,robot=arm,timeout_s=12)


if __name__=='__main__':
    main()
