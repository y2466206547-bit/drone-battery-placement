#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results/step_22_5_empty_bay_observation_baseline"
mask = np.asarray(Image.open(PRED_DIR / "empty_bay_aperture_prediction_mask.png"), dtype=bool)
depth_path = ROOT / "results/step_22_4_rear_empty_bay_observation/empty_bay_observation_depth_mm.png"
depth = np.asarray(Image.open(depth_path), dtype=float) / 1000.0
inner = np.zeros_like(mask)
inner[1:-1, 1:-1] = mask[1:-1,1:-1] & mask[:-2,1:-1] & mask[2:,1:-1] & mask[1:-1,:-2] & mask[1:-1,2:]
edge = mask & ~inner
ys, xs = np.where(edge & (depth > 0.2) & (depth < 0.5))
K = np.array([[320.0, 0, 320.0], [0, 320.0, 240.0], [0, 0, 1.0]])
z = depth[ys, xs]
points = np.column_stack(((xs-K[0,2])/K[0,0]*z, (ys-K[1,2])/K[1,1]*z, z))
center = points.mean(axis=0)
_, _, vh = np.linalg.svd(points-center, full_matrices=False)
normal = vh[-1]; normal /= np.linalg.norm(normal)
if normal[2] < 0: normal = -normal
rms = float(np.sqrt(np.mean(((points-center)@normal)**2)))
out = PRED_DIR / "step_22_5_no_gt_rim_edge_3d_prediction.json"
payload = {"stage":7,"step":"22.5","ground_truth_accessed":False,"method":"no-GT predicted aperture boundary-band RGB-D backprojection","point_count":int(len(points)),"plane":{"center_camera_m":center.round(6).tolist(),"normal_camera":normal.round(6).tolist(),"rms_residual_mm":round(rms*1000,4)},"boundary":"Boundary-band fit reduces rear-surface contamination but remains an initial geometric estimate."}
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n")
print(f"STEP_22_5_NO_GT_RIM_EDGE_3D: SUCCESS points={len(points)} rms_mm={rms*1000:.3f}")
print(out)
