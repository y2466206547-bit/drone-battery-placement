#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"results/step_22_5_empty_bay_observation_baseline"; S=ROOT/"results/step_22_4_rear_empty_bay_observation"
data=json.loads((D/"step_22_5_depth_edge_candidates.json").read_text())
rows=data["all_candidates"]; vals=np.asarray([r[3] for r in rows]); th=float(np.percentile(vals,50)); chosen=[r for r in rows if r[3]>=th]
def fit(name):
    p=np.asarray([[r[1],r[2]] for r in chosen if r[0]==name],float); c=p.mean(0); _,_,vh=np.linalg.svd(p-c,full_matrices=False); d=vh[0]; return [float(d[1]),float(-d[0]),float(-(d[1]*c[0]-d[0]*c[1]))],len(p)
lines={}; counts={}
for n in ("top","bottom","left","right"): lines[n],counts[n]=fit(n)
def cross(a,b):
    q=np.cross(a,b); return [float(q[0]/q[2]),float(q[1]/q[2])]
corners=[cross(lines["top"],lines["left"]),cross(lines["top"],lines["right"]),cross(lines["bottom"],lines["left"]),cross(lines["bottom"],lines["right"])]
audit=json.loads((S/"step_21_eye_in_hand_rgbd_audit.json").read_text())["frames"]["empty_bay_observation"]["targets"]
gt=np.asarray([audit[n]["pixel_uv"] for n in ("bay_mouth_y_minus_z_minus","bay_mouth_y_minus_z_plus","bay_mouth_y_plus_z_minus","bay_mouth_y_plus_z_plus")]); err=np.linalg.norm(np.asarray(corners)-gt,axis=1)
out={"stage":7,"step":"22.5","ground_truth_accessed":False,"method":"adaptive RGB-D edge line intersection","threshold":th,"line_counts":counts,"predicted_corners_uv":np.round(corners,3).tolist(),"evaluation":{"ground_truth_isolated":True,"corner_errors_px":np.round(err,3).tolist(),"mean_error_px":round(float(err.mean()),4),"max_error_px":round(float(err.max()),4)},"boundary":"Ground truth is read only after prediction; 3D corner fitting remains next."}
path=D/"step_22_5_adaptive_rim_corners.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_ADAPTIVE_CORNERS: SUCCESS mean_error_px={err.mean():.3f} max_error_px={err.max():.3f}"); print(path)
