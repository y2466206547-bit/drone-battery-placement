#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results/step_22_5_empty_bay_observation_baseline"; S=ROOT/"results/step_22_4_rear_empty_bay_observation"
pred=json.loads((D/"step_22_5_empty_bay_prediction.json").read_text()); bbox=pred["prediction"]["bbox_xyxy"]; rgb_depth=np.asarray(Image.open(S/"empty_bay_observation_depth_mm.png"),dtype=float)/1000
audit=json.loads((S/"step_21_eye_in_hand_rgbd_audit.json").read_text())["frames"]["empty_bay_observation"]; q=audit["camera_world_quaternion_ros"]; R=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix(); cp=np.asarray(audit["camera_world_position_m"])
uv=np.asarray([[bbox[0],bbox[1]],[bbox[0],bbox[3]],[bbox[2],bbox[1]],[bbox[2],bbox[3]]],float); world=[]
for u,v in uv:
    w=rgb_depth[max(0,int(v)-3):int(v)+4,max(0,int(u)-3):int(u)+4]; valid=w[(w>.2)&(w<.5)]; z=float(np.median(valid)); world.append((R@np.array([(u-320)/320*z,(v-240)/320*z,z])+cp).tolist())
world=np.asarray(world); names=["bay_mouth_y_minus_z_minus","bay_mouth_y_minus_z_plus","bay_mouth_y_plus_z_minus","bay_mouth_y_plus_z_plus"]; gt=np.asarray([audit["targets"][n]["world_position_m"] for n in names]); errors=np.linalg.norm(world-gt,axis=1)
out={"stage":7,"step":"22.5","method":"no-GT predicted bbox corners with RGB-D backprojection","ground_truth_isolation":True,"predicted_corner_world_m":world.round(6).tolist(),"ground_truth_corner_world_m":gt.round(6).tolist(),"corner_errors_mm":errors.round(4).tolist(),"mean_corner_error_mm":round(float(errors.mean()*1000),4),"max_corner_error_mm":round(float(errors.max()*1000),4),"boundary":"BBox corners are a first corner proposal; contour-derived corners and 6D control remain unimplemented."}
path=ROOT/"results/step_22_5_predicted_rim_corners_3d_evaluation.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n"); print(f"STEP_22_5_RIM_CORNERS_3D: SUCCESS mean_error_mm={errors.mean()*1000:.3f} max_error_mm={errors.max()*1000:.3f}"); print(path)
