#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results/step_22_5_empty_bay_observation_baseline"
pred=json.loads((D/"step_22_5_no_gt_rim_ransac_3d_prediction.json").read_text())
gt=json.loads((ROOT/"results/step_22_5_empty_bay_rim_3d_fit.json").read_text())
pc=np.asarray(pred["plane"]["center_camera_m"]); gc=np.asarray(gt["plane"]["center_camera_m"]); pn=np.asarray(pred["plane"]["normal_camera"]); gn=np.asarray(gt["plane"]["normal_camera"])
center_err=float(np.linalg.norm(pc-gc)); angle=float(np.degrees(np.arccos(np.clip(abs(np.dot(pn,gn)),-1,1))))
passed=bool(center_err<=.01 and angle<=5)
out={"stage":7,"step":"22.5","ground_truth_isolation":True,"measurements":{"center_error_mm":round(center_err*1000,4),"normal_angle_deg":round(angle,4),"predicted_rms_mm":pred["plane"]["rms_residual_mm"],"ground_truth_rms_mm":gt["plane"]["rms_residual_mm"]},"checks":{"center_error_under_10mm":center_err<=.01,"normal_angle_under_5deg":angle<=5},"passed":passed,"boundary":"Evaluation uses audited corner geometry; no-GT prediction remains single-frame and not closed-loop."}
path=ROOT/"results/step_22_5_ransac_3d_evaluation.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_RANSAC_3D_EVAL: {'SUCCESS' if passed else 'FAILED'} center_error_mm={center_err*1000:.3f} normal_angle_deg={angle:.3f}"); print(path)
