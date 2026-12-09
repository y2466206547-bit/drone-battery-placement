#!/usr/bin/env python3
import json, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
dirs=[ROOT/"results/step_22_5_dynamic_perturb_dyminus10_dzplus10",ROOT/"results/step_22_5_dynamic_perturb_dzplus10",ROOT/"results/step_22_5_dynamic_perturb_dyminus10"]
world=[]
with tempfile.TemporaryDirectory() as tmp:
  for i,d in enumerate(dirs):
    audit=json.loads((d/"step_21_eye_in_hand_rgbd_audit.json").read_text())["frames"]["empty_bay_observation"]
    out=Path(tmp)/str(i); subprocess.run(["python3",str(ROOT/"tools/run_step_22_5_empty_bay_observation_baseline.py"),"--rgb",str(d/"empty_bay_observation_rgb.png"),"--depth",str(d/"empty_bay_observation_depth_mm.png"),"--output-dir",str(out)],check=True,capture_output=True)
    u,v=json.loads((out/"step_22_5_empty_bay_prediction.json").read_text())["prediction"]["entrance_rim_center_uv"]
    depth=np.asarray(Image.open(d/"empty_bay_observation_depth_mm.png"),dtype=float)/1000
    ui,vi=int(round(u)),int(round(v)); window=depth[max(0,vi-5):vi+6,max(0,ui-5):ui+6]; valid=window[(window>.2)&(window<.5)]; z=float(np.median(valid)); q=audit["camera_world_quaternion_ros"]; R=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix(); p=np.asarray(audit["camera_world_position_m"])
    cam=np.array([(u-320)/320*z,(v-240)/320*z,z]); world.append((R@cam+p).tolist())
points=np.asarray(world); center=points.mean(0); spread=np.linalg.norm(points-center,axis=1)
stats={"max_point_spread_mm":round(float(spread.max()*1000),4),"rms_spread_mm":round(float(np.sqrt(np.mean(spread**2))*1000),4)}
out={"stage":7,"step":"22.5","method":"multi-view RGB-D world-frame fusion of audited bay-mouth center","view_count":len(world),"world_points_m":points.round(6).tolist(),"fused_center_world_m":center.round(6).tolist(),"statistics":stats,"boundary":"Camera-pose fusion is a geometric consistency check; it does not yet replace no-GT edge detection or control."}
path=ROOT/"results/step_22_5_multiview_3d_fusion.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_MULTIVIEW_3D: SUCCESS views={len(world)} max_spread_mm={spread.max()*1000:.3f}"); print(path)
