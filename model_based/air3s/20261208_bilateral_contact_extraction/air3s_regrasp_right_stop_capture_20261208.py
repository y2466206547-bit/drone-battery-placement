"""Take a stationary snapshot and read state after the right swing force stop."""
from contextlib import closing
import json
from pathlib import Path
import time

from flexivrdk import Mode
import numpy as np

from air3s_modelbased_adjust_a2_20261207 import open_status
from policy.deployment.live_approach import robot_sample
from teaching.camera_snapshot import check_camera,save_snapshot
from teaching.devices import Flexiv,Orbbec
from teaching.probe_robotiq_2f_status import serial_port

RUN=Path('/tmp/air3s-regrasp-right-view-20261208/20261208T054515.062054Z')
HD=(1280,800,10)

if __name__=='__main__':
    r=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    s=r.robot
    if not s.stopped() or s.busy():
        raise RuntimeError('Stationary arm is required')
    rows=[]
    for _ in range(30):
        values=robot_sample(s,Mode.IDLE)
        rows.append(values['wrench'])
        time.sleep(.03)
    out=RUN/'halt_hd'
    out.mkdir()
    with serial_port('/dev/ttyUSB0') as port:
        jaw=open_status(port,startup=True)
    check_camera()
    with closing(Orbbec(HD[2],exact_rgb=HD,exact_depth=HD)) as camera:
        if camera.metadata['serial']!='CV28460000FJ':
            raise RuntimeError('Wrong camera')
        save_snapshot(camera,out,robot=r,timeout_s=12)
    result=dict(tcp=list(s.states().tcp_pose),q=list(s.states().q),mode=s.mode().name,stopped=s.stopped(),
                jaw=jaw,median_wrench_world=np.median(rows,axis=0).tolist(),
                peak_abs_wrench_world=np.max(abs(np.asarray(rows)),axis=0).tolist())
    (out/'readback.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
