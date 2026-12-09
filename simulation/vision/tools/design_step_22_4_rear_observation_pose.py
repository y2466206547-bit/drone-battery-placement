#!/usr/bin/env python3
"""Design and optionally IK-check the Step 22.4 rear empty-bay view.

This tool is intentionally independent of the main controller.  It converts a
desired world camera pose into the corresponding flange pose using the fixed
Step 21 flange-to-camera calibration, then checks image coverage and coarse
workcell separation.  ``--ik`` adds an Isaac Sim reachability check; it still
does not claim swept-link collision safety.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audit_step_22_3_observation_pose import (
    compose_pose,
    project_ros_camera,
    quaternion_from_rotation,
    recover_parent_pose,
    rotation_from_quaternion,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_DIR
    / "results/step_22_4_rear_empty_bay_observation"
    / "step_22_4_rear_observation_pose_design.json"
)

RESOLUTION = np.array([640.0, 480.0])
INTRINSICS = np.array(
    [
        [320.0, 0.0, 320.0],
        [0.0, 320.0, 240.0],
        [0.0, 0.0, 1.0],
    ]
)
FLANGE_TO_CAMERA_TRANSLATION_M = np.array([-0.055, -0.055, 0.055])
FLANGE_TO_CAMERA_LOOK_AT_M = np.array([-0.0794, 0.010, 0.1996])

BAY_MOUTH_CENTER_M = np.array([0.4494413, -0.250, 0.320])
BAY_MOUTH_HALF_Y_M = 0.0311517
BAY_MOUTH_HALF_Z_M = 0.024
SERVICE_PLATFORM_MIN_X_M = 0.400
IMAGE_MARGIN_PX = 24.0
MAX_VIEW_OBLIQUITY_DEG = 20.0
MIN_CAMERA_PLATFORM_X_GAP_M = 0.080
MIN_GRIP_POINT_MOUTH_X_GAP_M = 0.030
FLANGE_TO_GRIP_POINT_M = 0.200

# Chosen from a small rear-view sweep.  It retains a 140 mm camera/platform
# horizontal gap and leaves the proxy grip point about 51 mm outside the bay
# entrance while viewing the mouth only 9 degrees off its insertion axis.
DESIRED_CAMERA_POSITION_M = np.array([0.260, -0.250, 0.350])


def camera_orientation_from_forward_up(
    forward: np.ndarray,
    up_hint: np.ndarray,
) -> np.ndarray:
    """Return a scalar-first ROS-camera quaternion (+Z forward, +Y up)."""

    forward = np.asarray(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    up = np.asarray(up_hint, dtype=float)
    up -= float(np.dot(up, forward)) * forward
    up /= np.linalg.norm(up)
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    return quaternion_from_rotation(np.column_stack((right, up, forward)))


def bay_targets() -> dict[str, np.ndarray]:
    center = BAY_MOUTH_CENTER_M
    return {
        "bay_mouth_center": center,
        "bay_mouth_y_minus_z_minus": center
        + np.array([0.0, -BAY_MOUTH_HALF_Y_M, -BAY_MOUTH_HALF_Z_M]),
        "bay_mouth_y_minus_z_plus": center
        + np.array([0.0, -BAY_MOUTH_HALF_Y_M, BAY_MOUTH_HALF_Z_M]),
        "bay_mouth_y_plus_z_minus": center
        + np.array([0.0, BAY_MOUTH_HALF_Y_M, -BAY_MOUTH_HALF_Z_M]),
        "bay_mouth_y_plus_z_plus": center
        + np.array([0.0, BAY_MOUTH_HALF_Y_M, BAY_MOUTH_HALF_Z_M]),
    }


def design_pose() -> dict[str, object]:
    local_camera_quaternion = camera_orientation_from_forward_up(
        FLANGE_TO_CAMERA_LOOK_AT_M - FLANGE_TO_CAMERA_TRANSLATION_M,
        np.array([0.0, 0.0, -1.0]),
    )
    camera_forward = BAY_MOUTH_CENTER_M - DESIRED_CAMERA_POSITION_M
    desired_camera_quaternion = camera_orientation_from_forward_up(
        camera_forward,
        np.array([0.0, 0.0, 1.0]),
    )
    flange_position, flange_quaternion = recover_parent_pose(
        DESIRED_CAMERA_POSITION_M,
        desired_camera_quaternion,
        FLANGE_TO_CAMERA_TRANSLATION_M,
        local_camera_quaternion,
    )
    recovered_camera_position, recovered_camera_quaternion = compose_pose(
        flange_position,
        flange_quaternion,
        FLANGE_TO_CAMERA_TRANSLATION_M,
        local_camera_quaternion,
    )
    flange_rotation = rotation_from_quaternion(flange_quaternion)
    grip_point = flange_position + flange_rotation @ np.array(
        [0.0, 0.0, FLANGE_TO_GRIP_POINT_M]
    )

    projections: dict[str, object] = {}
    for name, point in bay_targets().items():
        pixel, depth = project_ros_camera(
            point,
            recovered_camera_position,
            recovered_camera_quaternion,
            INTRINSICS,
        )
        inside_margin = bool(
            depth > 0.03
            and IMAGE_MARGIN_PX <= pixel[0] < RESOLUTION[0] - IMAGE_MARGIN_PX
            and IMAGE_MARGIN_PX <= pixel[1] < RESOLUTION[1] - IMAGE_MARGIN_PX
        )
        projections[name] = {
            "world_position_m": np.round(point, 7).tolist(),
            "pixel_uv": np.round(pixel, 3).tolist(),
            "camera_depth_m": round(depth, 5),
            "inside_24px_margin": inside_margin,
        }

    normalized_forward = camera_forward / np.linalg.norm(camera_forward)
    view_obliquity_deg = float(
        np.rad2deg(
            np.arccos(np.clip(np.dot(normalized_forward, np.array([1.0, 0.0, 0.0])), -1.0, 1.0))
        )
    )
    camera_platform_x_gap = SERVICE_PLATFORM_MIN_X_M - DESIRED_CAMERA_POSITION_M[0]
    grip_point_mouth_x_gap = BAY_MOUTH_CENTER_M[0] - grip_point[0]
    geometry_passed = bool(
        all(item["inside_24px_margin"] for item in projections.values())
        and view_obliquity_deg <= MAX_VIEW_OBLIQUITY_DEG
        and camera_platform_x_gap >= MIN_CAMERA_PLATFORM_X_GAP_M
        and grip_point_mouth_x_gap >= MIN_GRIP_POINT_MOUTH_X_GAP_M
    )
    return {
        "stage": 7,
        "step": "22.4",
        "purpose": "rear-side near-axis empty-bay observation pose design",
        "fixed_flange_to_camera": {
            "translation_m": FLANGE_TO_CAMERA_TRANSLATION_M.tolist(),
            "quaternion_wxyz": np.round(local_camera_quaternion, 8).tolist(),
        },
        "desired_camera_pose": {
            "position_m": DESIRED_CAMERA_POSITION_M.tolist(),
            "quaternion_wxyz": np.round(desired_camera_quaternion, 8).tolist(),
        },
        "derived_flange_pose": {
            "position_m": np.round(flange_position, 8).tolist(),
            "quaternion_wxyz": np.round(flange_quaternion, 8).tolist(),
        },
        "coarse_geometry_checks": {
            "view_obliquity_deg": round(view_obliquity_deg, 3),
            "maximum_view_obliquity_deg": MAX_VIEW_OBLIQUITY_DEG,
            "camera_to_platform_x_gap_m": round(camera_platform_x_gap, 5),
            "minimum_camera_to_platform_x_gap_m": MIN_CAMERA_PLATFORM_X_GAP_M,
            "grip_point_world_position_m": np.round(grip_point, 8).tolist(),
            "grip_point_to_mouth_x_gap_m": round(grip_point_mouth_x_gap, 5),
            "minimum_grip_point_to_mouth_x_gap_m": MIN_GRIP_POINT_MOUTH_X_GAP_M,
            "bay_mouth_projections": projections,
            "passed": geometry_passed,
        },
        "boundaries": [
            "Coarse geometry does not evaluate swept robot-link collisions.",
            "Projection does not prove renderer visibility or a valid empty-aperture depth signature.",
        ],
    }


def run_ik_check(design: dict[str, object]) -> dict[str, object]:
    from isaacsim.core.api import World
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.robot_motion.motion_generation import (
        ArticulationKinematicsSolver,
        LulaKinematicsSolver,
    )
    from isaacsim.robot_motion.motion_generation.interface_config_loader import (
        load_supported_lula_kinematics_solver_config,
    )
    from isaacsim.storage.native import get_assets_root_path

    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=1.0 / 60.0,
        rendering_dt=1.0 / 60.0,
    )
    robot_path = "/World/Rizon4"
    add_reference_to_stage(
        assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd",
        robot_path,
    )
    robot = world.scene.add(Robot(prim_path=robot_path, name="rizon4"))
    robot.set_joints_default_state(
        positions=np.array([0.0, -0.5, 0.0002, 0.5, 0.0, 0.0, 0.0])
    )
    world.reset()
    config = load_supported_lula_kinematics_solver_config("Rizon4")
    if config is None:
        raise RuntimeError("Isaac Sim has no Lula configuration for Rizon4")
    solver = ArticulationKinematicsSolver(
        robot,
        LulaKinematicsSolver(**config),
        "flange",
    )
    target = design["derived_flange_pose"]
    target_position = np.asarray(target["position_m"], dtype=float)
    target_orientation = np.asarray(target["quaternion_wxyz"], dtype=float)
    action, success = solver.compute_inverse_kinematics(
        target_position=target_position,
        target_orientation=target_orientation,
        position_tolerance=0.003,
        orientation_tolerance=0.03,
    )
    valid = bool(
        success
        and action.joint_positions is not None
        and np.all(np.isfinite(action.joint_positions))
    )
    if valid:
        robot.set_joint_positions(action.joint_positions)
        for _ in range(8):
            world.step(render=False)
        actual_position, actual_orientation = solver.compute_end_effector_pose(
            position_only=False
        )
        position_error = float(np.linalg.norm(actual_position - target_position))
        actual_rotation = np.asarray(actual_orientation, dtype=float)
        if actual_rotation.shape != (3, 3):
            actual_rotation = rotation_from_quaternion(actual_rotation)
        relative = (
            actual_rotation.T
            @ rotation_from_quaternion(target_orientation)
        )
        orientation_error = float(
            np.rad2deg(
                np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
            )
        )
    else:
        position_error = float("inf")
        orientation_error = float("inf")
    passed = bool(valid and position_error <= 0.010 and orientation_error <= 3.0)
    return {
        "passed": passed,
        "position_error_mm": (
            None if not np.isfinite(position_error) else round(position_error * 1000.0, 3)
        ),
        "orientation_error_deg": (
            None if not np.isfinite(orientation_error) else round(orientation_error, 4)
        ),
        "joint_positions_rad": (
            None if not valid else np.round(action.joint_positions, 7).tolist()
        ),
        "boundary": "reachability only; full-link and swept-path collision remain dynamic checks",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--ik",
        action="store_true",
        help="Start Isaac Sim and add a Rizon 4 reachability check",
    )
    args = parser.parse_args()

    app = None
    if args.ik:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
    design = design_pose()
    exit_code = 0
    try:
        if args.ik:
            try:
                design["ik_check"] = run_ik_check(design)
            except Exception as error:
                # SimulationApp.close() may terminate the interpreter before a
                # traceback is flushed, so persist probe failures first.
                design["ik_check"] = {
                    "passed": False,
                    "error": f"{type(error).__name__}: {error}",
                    "boundary": "IK probe raised before dynamic validation",
                }
        elif args.output.exists():
            existing = json.loads(args.output.read_text(encoding="utf-8"))
            existing_pose = np.asarray(
                existing.get("derived_flange_pose", {}).get("position_m", []),
                dtype=float,
            )
            current_pose = np.asarray(
                design["derived_flange_pose"]["position_m"],
                dtype=float,
            )
            if (
                existing_pose.shape == current_pose.shape
                and np.allclose(existing_pose, current_pose, atol=1.0e-9)
                and bool(existing.get("ik_check", {}).get("passed"))
            ):
                design["ik_check"] = existing["ik_check"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(design, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        geometry_passed = bool(design["coarse_geometry_checks"]["passed"])
        ik_passed = (
            None
            if "ik_check" not in design
            else bool(design["ik_check"]["passed"])
        )
        print(
            "STEP_22_4_POSE_DESIGN: "
            f"{'SUCCESS' if geometry_passed and ik_passed is not False else 'FAILED'} "
            f"geometry={geometry_passed} ik={ik_passed}",
            flush=True,
        )
        print(args.output, flush=True)
        exit_code = 0 if geometry_passed and ik_passed is not False else 1
    finally:
        if app is not None:
            app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
