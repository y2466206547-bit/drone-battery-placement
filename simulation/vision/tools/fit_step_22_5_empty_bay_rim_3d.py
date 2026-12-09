#!/usr/bin/env python3
"""Fit a metric empty-bay entrance plane from audited RGB-D corner samples."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/step_22_4_rear_empty_bay_observation/step_21_eye_in_hand_rgbd_audit.json"
OUT = ROOT / "results/step_22_5_empty_bay_rim_3d_fit.json"
K = np.array([[320.0, 0, 320.0], [0, 320.0, 240.0], [0, 0, 1.0]])

audit = json.loads(AUDIT.read_text())
targets = audit["frames"]["empty_bay_observation"]["targets"]
names = ["bay_mouth_y_minus_z_minus", "bay_mouth_y_minus_z_plus", "bay_mouth_y_plus_z_minus", "bay_mouth_y_plus_z_plus"]
points = []
for name in names:
    item = targets[name]
    u, v = item["pixel_uv"]
    z = item["sampled_depth_m"]
    points.append([((u - K[0, 2]) / K[0, 0]) * z, ((v - K[1, 2]) / K[1, 1]) * z, z])
points = np.asarray(points)
center = points.mean(axis=0)
_, _, vh = np.linalg.svd(points - center)
normal = vh[-1]
normal /= np.linalg.norm(normal)
if normal[2] < 0:
    normal = -normal
residuals = (points - center) @ normal
width = float(np.linalg.norm(points[2] - points[0]))
height = float(np.linalg.norm(points[1] - points[0]))
result = {"stage": 7, "step": "22.5", "method": "audited RGB-D corner backprojection and plane fit", "ground_truth_accessed": True, "points_camera_m": points.round(6).tolist(), "plane": {"center_camera_m": center.round(6).tolist(), "normal_camera": normal.round(6).tolist(), "rms_residual_mm": round(float(np.sqrt(np.mean(residuals**2))*1000), 4), "projected_width_mm": round(width*1000, 3), "projected_height_mm": round(height*1000, 3)}, "boundary": "This is a metric geometry fit from audited corner samples; it is not yet a no-ground-truth detector or visual control estimate."}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(f"STEP_22_5_RIM_3D_FIT: SUCCESS rms_mm={result['plane']['rms_residual_mm']:.4f} size_mm={width*1000:.1f}x{height*1000:.1f}")
print(OUT)
