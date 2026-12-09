#!/usr/bin/env python3
"""Calibrate the Step 23.9 detector bias at the final safe route pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = PROJECT_ROOT / "results/step_23_9_final_safe_visual_ypos_zneg"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/step_23_9_wrist_empty_bay_route_view_bias_calibration.json"
)
OBSERVATION_LABEL = "wrist_empty_bay_route_observation"
POSITION_TOLERANCE_M = 1e-5
ORIENTATION_TOLERANCE_DEG = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def quaternion_distance_deg(lhs: np.ndarray, rhs: np.ndarray) -> float:
    lhs = lhs / np.linalg.norm(lhs)
    rhs = rhs / np.linalg.norm(rhs)
    cosine = float(np.clip(abs(np.dot(lhs, rhs)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(cosine)))


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    runtime_path = run_dir / "step_23_9_runtime.json"
    audit_path = run_dir / "step_21_eye_in_hand_rgbd_audit.json"
    runtime: dict[str, Any] = json.loads(
        runtime_path.read_text(encoding="utf-8")
    )
    audit: dict[str, Any] = json.loads(audit_path.read_text(encoding="utf-8"))
    if runtime.get("ground_truth_accessed") is not False:
        raise ValueError("Runtime stream does not certify truth isolation")
    frames = runtime.get("frames", [])
    if not frames:
        raise ValueError("Runtime stream has no frames")
    stable_frame = frames[-1]
    if stable_frame["temporal"]["state"] != "tracking_shadow":
        raise ValueError("Final runtime frame is not a tracking frame")
    sensor_path = Path(stable_frame["sensor_frame_path"]).resolve()
    sensor: dict[str, Any] = json.loads(sensor_path.read_text(encoding="utf-8"))
    observation = audit["frames"][OBSERVATION_LABEL]
    projected_mouth_uv = np.asarray(
        observation["targets"]["bay_mouth_center"]["pixel_uv"],
        dtype=float,
    )
    raw_detector_uv = np.asarray(
        stable_frame["detector"]["raw_entrance_rim_center_uv"],
        dtype=float,
    )
    runtime_position = np.asarray(
        sensor["camera_world_position_m"],
        dtype=float,
    )
    runtime_quaternion = np.asarray(
        sensor["camera_world_quaternion_ros_wxyz"],
        dtype=float,
    )
    audit_position = np.asarray(
        observation["camera_world_position_m"],
        dtype=float,
    )
    audit_quaternion = np.asarray(
        observation["camera_world_quaternion_ros"],
        dtype=float,
    )
    position_delta_m = float(np.linalg.norm(runtime_position - audit_position))
    orientation_delta_deg = quaternion_distance_deg(
        runtime_quaternion,
        audit_quaternion,
    )
    if position_delta_m > POSITION_TOLERANCE_M:
        raise ValueError(
            f"Runtime/audit camera positions differ by {position_delta_m} m"
        )
    if orientation_delta_deg > ORIENTATION_TOLERANCE_DEG:
        raise ValueError(
            "Runtime/audit camera orientations differ by "
            f"{orientation_delta_deg} deg"
        )
    detector_bias_uv = raw_detector_uv - projected_mouth_uv
    output = {
        "stage": 7,
        "step": "23.9",
        "schema": "step_23_9_wrist_empty_bay_bias_v1",
        "method": (
            "offline detector-to-projected-mouth pixel bias at the final "
            "collision-audited route observation pose"
        ),
        "ground_truth_accessed_during_offline_calibration": True,
        "ground_truth_accessed_at_runtime": False,
        "source_run": str(run_dir.relative_to(PROJECT_ROOT)),
        "source_runtime": str(runtime_path.relative_to(PROJECT_ROOT)),
        "source_audit": str(audit_path.relative_to(PROJECT_ROOT)),
        "source_sensor_packet": str(
            sensor_path.relative_to(PROJECT_ROOT)
        ),
        "runtime_sequence_id": int(stable_frame["sequence_id"]),
        "detector_entrance_rim_center_uv": np.round(
            raw_detector_uv,
            7,
        ).tolist(),
        "audit_projected_mouth_center_uv": np.round(
            projected_mouth_uv,
            7,
        ).tolist(),
        "detector_to_mouth_pixel_bias_uv": np.round(
            detector_bias_uv,
            7,
        ).tolist(),
        "camera_pose_consistency": {
            "translation_delta_mm": round(position_delta_m * 1000.0, 7),
            "orientation_delta_deg": round(orientation_delta_deg, 7),
        },
        "entrance_plane_world_x_m": float(
            observation["targets"]["bay_mouth_center"]["world_position_m"][0]
        ),
        "nominal_mouth_center_world_m": observation["targets"][
            "bay_mouth_center"
        ]["world_position_m"],
        "boundary": (
            "Only this offline calibration reads the audit projection. "
            "Runtime localization reads the frozen bias, sanitized sensor "
            "packets and clean RGB-D, and never reads audit targets."
        ),
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_23_9_VIEW_BIAS_CALIBRATION: PASS "
        f"bias_uv={np.round(detector_bias_uv, 4).tolist()} "
        f"pose_delta_mm={position_delta_m * 1000.0:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
