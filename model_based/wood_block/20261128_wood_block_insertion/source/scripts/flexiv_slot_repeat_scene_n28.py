import json
import sys
from pathlib import Path

import cv2
import numpy as np

from flexiv_wood_slot_multiview_n28 import create_camera, readiness

out = Path(sys.argv[1])
robot = readiness()
before = robot.states()
with create_camera('orbbec-gemini305', width=1280, height=800, fps=10) as camera:
    camera.capture_frame(warmup_frames=8)
    frames = [camera.capture_frame().require_color().copy() for _ in range(3)]
    intrinsics = camera.get_intrinsics().to_dict()
after = robot.states()
if not robot.stopped() or np.max(np.abs(np.asarray(after.q)-before.q)) > np.deg2rad(.04):
    raise RuntimeError('The robot moved during the stationary capture.')
if not cv2.imwrite(str(out.with_suffix('.png')),np.rint(np.mean(frames,axis=0)).astype(np.uint8)):
    raise RuntimeError('The stationary image could not be saved.')
out.with_suffix('.json').write_text(json.dumps({'tcp':list(after.tcp_pose),'intrinsics':intrinsics},indent=2))
print('IDLE TCP MM',np.round(1000*np.asarray(after.tcp_pose[:3]),2).tolist())
