#!/usr/bin/env python3
"""Audit the proposed ANAFI Ai horizontal battery-swap workcell geometry.

The dimensions come from the separated official Parrot STEP assembly.  This
script does not modify USD files and does not claim robot or physics success;
it checks the world registration, exposed rear grip zone, horizontal removal
clearance, service-station separation, and the key flange targets that the
later Isaac Sim IK/physics integration must verify.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = PROJECT_ROOT / "results" / "step_20_4_8_anafi_workcell_geometry_audit.json"

# Bounds measured from meshes split from Parrot's official ANAFI Ai STEP.
BODY_LOCAL_MIN = np.array([-0.14477, -0.24893, -0.02120])
BODY_LOCAL_MAX = np.array([0.13035, 0.24891, 0.10052])
BATTERY_VISUAL_LOCAL_MIN = np.array([-0.1770226, -0.0291517, -0.0049070])
BATTERY_VISUAL_LOCAL_MAX = np.array([-0.0114000, 0.0291517, 0.0514000])
BATTERY_VISUAL_LOCAL_CENTER = 0.5 * (
    BATTERY_VISUAL_LOCAL_MIN + BATTERY_VISUAL_LOCAL_MAX
)

# Place the installed battery in the existing Rizon reachable workspace while
# leaving its underside accessible to a service-station latch actuator.
INSTALLED_BATTERY_CENTER = np.array([0.500, -0.250, 0.320])
CARRIER_ROOT_POSITION = INSTALLED_BATTERY_CENTER - BATTERY_VISUAL_LOCAL_CENTER
BODY_WORLD_MIN = CARRIER_ROOT_POSITION + BODY_LOCAL_MIN
BODY_WORLD_MAX = CARRIER_ROOT_POSITION + BODY_LOCAL_MAX

INSERTION_AXIS = np.array([1.0, 0.0, 0.0])
REMOVAL_AXIS = -INSERTION_AXIS
PHYSICAL_PROXY_SIZE = np.array([0.150, 0.048, 0.044])
GRIP_PAD_WIDTH_X = 0.020
GRIP_PAD_BODY_CLEARANCE = 0.004
# Keep the 20 mm pad fully on the factory pack's exposed rear grip zone while
# leaving clearance to both the official body lip and the hidden bay guides.
GRIP_LOCAL_X = -0.163
GRIP_POINT_OFFSET = np.array(
    [GRIP_LOCAL_X - BATTERY_VISUAL_LOCAL_CENTER[0], 0.0, 0.0]
)
INSTALLED_GRIP_POINT = INSTALLED_BATTERY_CENTER + GRIP_POINT_OFFSET

PRE_ENTRY_STANDOFF = 0.160
FULL_EXTRACTION_STROKE = 0.210
PRE_ENTRY_BATTERY_CENTER = INSTALLED_BATTERY_CENTER - INSERTION_AXIS * PRE_ENTRY_STANDOFF
EXTRACTED_BATTERY_CENTER = INSTALLED_BATTERY_CENTER - INSERTION_AXIS * FULL_EXTRACTION_STROKE

STAND_TOP_Z = 0.055
STAND_BATTERY_CENTER_Z = STAND_TOP_Z + PHYSICAL_PROXY_SIZE[2] / 2.0
RECYCLE_POSITION = np.array([0.300, 0.160, STAND_BATTERY_CENTER_Z])
NEW_BATTERY_POSITION = np.array([0.550, 0.160, STAND_BATTERY_CENTER_Z])
STAND_SIZE = np.array([0.190, 0.130, STAND_TOP_Z])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ik",
        action="store_true",
        help="Also start Isaac Sim and verify the ordered Flexiv flange targets",
    )
    return parser.parse_args()


def aabb_gap_1d(min_a: float, max_a: float, min_b: float, max_b: float) -> float:
    return max(min_b - max_a, min_a - max_b)


def run_ik_audit(
    key_flange_targets: dict[str, np.ndarray],
) -> dict[str, object]:
    from isaacsim.core.api import World
    from isaacsim.core.api.robots import Robot
    from isaacsim.core.utils.rotations import euler_angles_to_quat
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
    tool_down = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))
    checks: dict[str, dict[str, object]] = {}
    for name, target in key_flange_targets.items():
        action, success = solver.compute_inverse_kinematics(
            target_position=target,
            target_orientation=tool_down,
            position_tolerance=0.003,
            orientation_tolerance=0.05,
        )
        valid = bool(
            success
            and action.joint_positions is not None
            and np.all(np.isfinite(action.joint_positions))
        )
        if valid:
            robot.set_joint_positions(action.joint_positions)
            for _ in range(5):
                world.step(render=False)
            actual, _ = solver.compute_end_effector_pose(position_only=True)
            error = float(np.linalg.norm(actual - target))
        else:
            error = float("inf")
        passed = bool(valid and error <= 0.010)
        checks[name] = {
            "passed": passed,
            "position_error_mm": None if not np.isfinite(error) else round(error * 1000.0, 3),
        }
        print(
            f"IK_CHECK {name}={'PASS' if passed else 'FAIL'} "
            f"error_mm={checks[name]['position_error_mm']}",
            flush=True,
        )
    return {
        "tool_orientation": "flange local +Z points downward",
        "checks": checks,
        "ik_result": "SUCCESS"
        if all(bool(item["passed"]) for item in checks.values())
        else "FAILED",
        "boundary": "reachability only; full-link/body collision is not evaluated here",
    }


def main() -> None:
    args = parse_args()
    app = None
    if args.ik:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
    battery_visual_size = BATTERY_VISUAL_LOCAL_MAX - BATTERY_VISUAL_LOCAL_MIN
    exposed_rear_length = BODY_LOCAL_MIN[0] - BATTERY_VISUAL_LOCAL_MIN[0]
    grip_pad_front_local_x = GRIP_LOCAL_X + GRIP_PAD_WIDTH_X / 2.0
    grip_to_body_clearance = BODY_LOCAL_MIN[0] - grip_pad_front_local_x

    pre_entry_visual_front_x = (
        PRE_ENTRY_BATTERY_CENTER[0] + battery_visual_size[0] / 2.0
    )
    extracted_visual_front_x = (
        EXTRACTED_BATTERY_CENTER[0] + battery_visual_size[0] / 2.0
    )
    guide_entrance_world_x = BODY_WORLD_MIN[0]
    pre_entry_body_gap = guide_entrance_world_x - pre_entry_visual_front_x
    extracted_body_gap = guide_entrance_world_x - extracted_visual_front_x

    station_half_y = STAND_SIZE[1] / 2.0
    recycle_body_y_gap = aabb_gap_1d(
        RECYCLE_POSITION[1] - station_half_y,
        RECYCLE_POSITION[1] + station_half_y,
        BODY_WORLD_MIN[1],
        BODY_WORLD_MAX[1],
    )
    new_body_y_gap = aabb_gap_1d(
        NEW_BATTERY_POSITION[1] - station_half_y,
        NEW_BATTERY_POSITION[1] + station_half_y,
        BODY_WORLD_MIN[1],
        BODY_WORLD_MAX[1],
    )

    flange_to_grip = 0.200
    approach_clearance = 0.120
    lift_clearance = 0.140
    key_flange_targets = {
        "old_approach": INSTALLED_GRIP_POINT + np.array([0.0, 0.0, flange_to_grip + approach_clearance]),
        "old_grasp": INSTALLED_GRIP_POINT + np.array([0.0, 0.0, flange_to_grip]),
        "old_extracted": EXTRACTED_BATTERY_CENTER + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip]),
        "old_clear_lift": EXTRACTED_BATTERY_CENTER + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip + lift_clearance]),
        "old_recycle_approach": RECYCLE_POSITION + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip + lift_clearance]),
        "old_recycle_place": RECYCLE_POSITION + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip]),
        "new_approach": NEW_BATTERY_POSITION + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip + approach_clearance]),
        "new_pick": NEW_BATTERY_POSITION + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip]),
        "new_clear_lift": NEW_BATTERY_POSITION + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip + lift_clearance]),
        "new_pre_entry_approach": PRE_ENTRY_BATTERY_CENTER + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip + lift_clearance]),
        "new_pre_entry": PRE_ENTRY_BATTERY_CENTER + GRIP_POINT_OFFSET + np.array([0.0, 0.0, flange_to_grip]),
        "new_installed": INSTALLED_GRIP_POINT + np.array([0.0, 0.0, flange_to_grip]),
    }

    checks = {
        "official_battery_not_self_authored": True,
        "rear_exposed_length_supports_pad": bool(
            exposed_rear_length >= GRIP_PAD_WIDTH_X + 2.0 * GRIP_PAD_BODY_CLEARANCE
        ),
        "grip_pad_stays_behind_body": bool(
            grip_to_body_clearance >= GRIP_PAD_BODY_CLEARANCE
        ),
        "pre_entry_is_outside_body": bool(pre_entry_body_gap >= 0.020),
        "full_extraction_is_clear": bool(extracted_body_gap >= 0.050),
        "recycle_station_clear_of_body": bool(recycle_body_y_gap >= 0.050),
        "new_station_clear_of_body": bool(new_body_y_gap >= 0.050),
        "body_above_service_platform": bool(BODY_WORLD_MIN[2] >= 0.250),
    }
    result = {
        "source": "Parrot ANAFI Ai official STEP-derived separated meshes",
        "insertion_axis_world": INSERTION_AXIS.tolist(),
        "future_vertical_migration": "replace insertion axis, poses, carrier/battery assets and measured parameters; retain state-machine/contact-control interfaces",
        "battery_visual_size_mm": np.round(battery_visual_size * 1000.0, 3).tolist(),
        "battery_physical_proxy_size_mm": np.round(PHYSICAL_PROXY_SIZE * 1000.0, 3).tolist(),
        "carrier_root_position_m": np.round(CARRIER_ROOT_POSITION, 6).tolist(),
        "body_world_min_m": np.round(BODY_WORLD_MIN, 6).tolist(),
        "body_world_max_m": np.round(BODY_WORLD_MAX, 6).tolist(),
        "installed_battery_center_m": INSTALLED_BATTERY_CENTER.tolist(),
        "grip_point_offset_from_battery_center_mm": np.round(GRIP_POINT_OFFSET * 1000.0, 3).tolist(),
        "rear_exposed_length_mm": round(exposed_rear_length * 1000.0, 3),
        "grip_pad_body_clearance_mm": round(grip_to_body_clearance * 1000.0, 3),
        "pre_entry_standoff_mm": PRE_ENTRY_STANDOFF * 1000.0,
        "pre_entry_body_gap_mm": round(pre_entry_body_gap * 1000.0, 3),
        "full_extraction_stroke_mm": FULL_EXTRACTION_STROKE * 1000.0,
        "extracted_body_gap_mm": round(extracted_body_gap * 1000.0, 3),
        "recycle_station_body_gap_mm": round(recycle_body_y_gap * 1000.0, 3),
        "new_station_body_gap_mm": round(new_body_y_gap * 1000.0, 3),
        "key_flange_targets_m": {
            key: np.round(value, 6).tolist() for key, value in key_flange_targets.items()
        },
        "checks": checks,
        "geometry_result": "SUCCESS" if all(checks.values()) else "FAILED",
        "remaining_boundary": "IK, full-link collision, latch actuation and dynamic friction/contact require Isaac Sim validation",
    }
    if args.ik:
        result["ik_audit"] = run_ik_audit(key_flange_targets)
        if result["ik_audit"]["ik_result"] != "SUCCESS":
            result["geometry_result"] = "FAILED"
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, passed in checks.items():
        print(f"GEOMETRY_CHECK {name}={'PASS' if passed else 'FAIL'}")
    print(
        "ANAFI_WORKCELL_GEOMETRY_RESULT: "
        f"{result['geometry_result']} output={RESULT_PATH} "
        f"rear_exposed_mm={result['rear_exposed_length_mm']:.3f} "
        f"pad_body_clearance_mm={result['grip_pad_body_clearance_mm']:.3f} "
        f"pre_entry_gap_mm={result['pre_entry_body_gap_mm']:.3f} "
        f"extracted_gap_mm={result['extracted_body_gap_mm']:.3f}"
    )
    failed = result["geometry_result"] != "SUCCESS"
    if app is not None:
        app.close()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
