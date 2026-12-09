#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results/step_22_5_empty_bay_observation_baseline"
mask=np.asarray(Image.open(D/"empty_bay_aperture_prediction_mask.png"),dtype=bool); depth=np.asarray(Image.open(ROOT/"results/step_22_4_rear_empty_bay_observation/empty_bay_observation_depth_mm.png"),dtype=float)/1000
y,x=np.where(mask&(depth>.2)&(depth<.5)); z=depth[y,x]; P=np.column_stack(((x-320)/320*z,(y-240)/320*z,z)); rng=np.random.default_rng(22)
best=None
for _ in range(1000):
    a,b,c=P[rng.choice(len(P),3,replace=False)]; n=np.cross(b-a,c-a); norm=np.linalg.norm(n)
    if norm<1e-8: continue
    n/=norm
    if abs(float(n[2])) < np.cos(np.deg2rad(12.0)):
        continue
    if n[2] < 0: n = -n
    d=np.abs((P-a)@n); inliers=d<.003
    if best is None or inliers.sum()>best[0]: best=(int(inliers.sum()),inliers)
inliers=best[1]; C=P[inliers].mean(0); _,_,vh=np.linalg.svd(P[inliers]-C,full_matrices=False); n=vh[-1]; n/=np.linalg.norm(n)
if n[2]<0:n=-n
rms=float(np.sqrt(np.mean(((P[inliers]-C)@n)**2)))
out=D/"step_22_5_no_gt_rim_ransac_3d_prediction.json"
payload={"stage":7,"step":"22.5","ground_truth_accessed":False,"method":"no-GT aperture RGB-D RANSAC plane fit","point_count":int(len(P)),"inlier_count":int(inliers.sum()),"inlier_ratio":round(float(inliers.mean()),5),"plane":{"center_camera_m":C.round(6).tolist(),"normal_camera":n.round(6).tolist(),"rms_residual_mm":round(rms*1000,4)},"boundary":"RANSAC rejects rear-surface outliers but remains a single-frame geometric estimate."}
out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_NO_GT_RANSAC_3D: SUCCESS inliers={inliers.sum()} rms_mm={rms*1000:.3f}"); print(out)
