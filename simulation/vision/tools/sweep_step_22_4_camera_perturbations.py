#!/usr/bin/env python3
"""Sweep small rear-camera position perturbations before dynamic rerendering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "tools"))
from design_step_22_4_rear_observation_pose import (  # noqa: E402
    BAY_MOUTH_CENTER_M, DESIRED_CAMERA_POSITION_M, bay_targets, camera_orientation_from_forward_up,
    compose_pose, project_ros_camera, recover_parent_pose, rotation_from_quaternion,
    FLANGE_TO_CAMERA_TRANSLATION_M, FLANGE_TO_CAMERA_LOOK_AT_M, INTRINSICS,
)
from audit_step_22_3_observation_pose import quaternion_from_rotation  # noqa: E402

OUT = PROJECT_DIR / "results/step_22_5_empty_bay_observation_baseline/step_22_4_camera_perturbation_sweep.json"


def main() -> int:
    offsets = [(dy, dz) for dy in (-0.01, 0.0, 0.01) for dz in (-0.01, 0.0, 0.01)]
    rows = []
    for dy, dz in offsets:
        camera = DESIRED_CAMERA_POSITION_M + np.array([0.0, dy, dz])
        local_q = camera_orientation_from_forward_up(
            FLANGE_TO_CAMERA_LOOK_AT_M - FLANGE_TO_CAMERA_TRANSLATION_M, np.array([0.0, 0.0, -1.0])
        )
        desired_q = camera_orientation_from_forward_up(BAY_MOUTH_CENTER_M - camera, np.array([0.0, 0.0, 1.0]))
        flange_p, flange_q = recover_parent_pose(camera, desired_q, FLANGE_TO_CAMERA_TRANSLATION_M, local_q)
        recovered_p, recovered_q = compose_pose(flange_p, flange_q, FLANGE_TO_CAMERA_TRANSLATION_M, local_q)
        pixels = []
        for point in bay_targets().values():
            pixel, depth = project_ros_camera(point, recovered_p, recovered_q, INTRINSICS)
            pixels.append((pixel, depth))
        uv = np.asarray([p for p, _ in pixels])
        depths = np.asarray([d for _, d in pixels])
        inside = bool(np.all((uv[:, 0] >= 24) & (uv[:, 0] < 616) & (uv[:, 1] >= 24) & (uv[:, 1] < 456) & (depths > 0.03)))
        rows.append({"offset_y_m": dy, "offset_z_m": dz, "mouth_bbox_px": [float(uv[:,0].min()), float(uv[:,1].min()), float(uv[:,0].max()), float(uv[:,1].max())], "inside_margin": inside})
    payload = {"step": "22.5", "method": "offline geometric camera perturbation sweep", "perturbation_grid_m": {"y": [-0.01, 0, 0.01], "z": [-0.01, 0, 0.01]}, "cases": rows, "all_inside_margin": all(r["inside_margin"] for r in rows), "boundary": "This is pose geometry only; dynamic rerendered RGB-D and detector evaluation remain required."}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_22_4_CAMERA_SWEEP: {'SUCCESS' if payload['all_inside_margin'] else 'FAILED'} cases={len(rows)}")
    print(OUT)
    return 0 if payload["all_inside_margin"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
