#!/usr/bin/env python3
"""Stage-6 drone battery swap with numerical IK and hybrid insertion control.

The deterministic workflow uses a Flexiv Rizon 4 and a physical friction
gripper to extract an old battery, recycle it, grasp a new battery, align it
above a collision-enabled bay, and insert it with XY/attitude position control
plus Z-axis force/admittance control.  No learned policy or motion planner is
used; arm targets are solved with Lula inverse kinematics.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without the Isaac Sim window")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40000,
        help="Stop after this many physics steps (default: 40000)",
    )
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.0,
        help="Wall-clock delay after each physics step; use 0.04 for a slower demo",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the Isaac Sim window open after the task finishes",
    )
    parser.add_argument(
        "--old-battery-xy-mm",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=(0.0, 0.0),
        help="Initial old-battery XY perturbation in millimeters, relative to the nominal bay pose",
    )
    parser.add_argument(
        "--new-battery-xy-mm",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=(0.0, 0.0),
        help="Initial new-battery XY perturbation in millimeters, relative to the nominal pickup pose",
    )
    parser.add_argument(
        "--old-battery-yaw-deg",
        type=float,
        default=0.0,
        help="Initial old-battery yaw perturbation in degrees",
    )
    parser.add_argument(
        "--new-battery-yaw-deg",
        type=float,
        default=0.0,
        help="Initial new-battery yaw perturbation in degrees",
    )
    parser.add_argument(
        "--battery-mass",
        type=float,
        default=0.50,
        help="Battery mass in kilograms for regression tests",
    )
    parser.add_argument(
        "--friction-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to battery/finger static and dynamic friction",
    )
    parser.add_argument(
        "--trace-axial-force",
        type=Path,
        default=None,
        help="Optional CSV path for per-step force_insert_new axial force diagnostics",
    )
    parser.add_argument(
        "--trace-contact-breakdown",
        type=Path,
        default=None,
        help="Optional CSV path for per-step force_insert_new contact component and equivalent force diagnostics",
    )
    return parser.parse_args()


ARGS = parse_args()
sys.stdout.reconfigure(line_buffering=True)
simulation_app = SimulationApp({"headless": ARGS.headless})

# Isaac Sim modules must be imported after SimulationApp is created.
import carb
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.api.sensors import RigidContactView
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.numpy.rotations import quats_to_rot_matrices
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.core.utils.xforms import get_world_pose
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    load_supported_lula_kinematics_solver_config,
)
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

ROBOT_PRIM_PATH = "/World/Rizon4"
ROBOT_NAME = "rizon4"
LULA_ROBOT_NAME = "Rizon4"
END_EFFECTOR_FRAME = "flange"
END_EFFECTOR_PRIM_PATH = f"{ROBOT_PRIM_PATH}/flange"
GRIPPER_MODEL_NAME = "ROBOTIQ 2F-85 Adaptive Gripper"
PHYSICAL_GRIPPER_ROOT_PATH = f"{END_EFFECTOR_PRIM_PATH}/ROBOTIQ2F85Adaptive"
LOCAL_ROBOTIQ_2F85_USD_PATH = (
    Path(__file__).resolve().parent
    / "assets"
    / "robotiq_2f85"
    / "usd"
    / "robotiq_arg2f_85_imported.usd"
)
LEFT_FINGER_PATH = "/World/PhysicalGripper/LeftFinger"
RIGHT_FINGER_PATH = "/World/PhysicalGripper/RightFinger"
GRIPPER_STEM_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperCylindricalStem"
GRIPPER_MOUNT_PLATE_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperCylindricalMount"
GRIPPER_PALM_BODY_PATH = "/World/PhysicalGripper/PalmBody"
GRIPPER_FIXED_JOINT_PATH = "/World/PhysicalGripper/FlangeFixedJoint"
LEFT_SLIDE_PATH = "/World/PhysicalGripper/LeftSlide"
RIGHT_SLIDE_PATH = "/World/PhysicalGripper/RightSlide"
ROBOTIQ_VISUAL_ROOT_JOINT_PATH = f"{PHYSICAL_GRIPPER_ROOT_PATH}/root_joint"
ROBOTIQ_VISUAL_LEFT_PATHS = [
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_outer_knuckle",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_outer_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_inner_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_inner_finger_pad",
]
ROBOTIQ_VISUAL_RIGHT_PATHS = [
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_knuckle",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_outer_knuckle",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_outer_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_finger",
    f"{ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_finger_pad",
]
ROBOTIQ_VISUAL_LEFT_PAD_DEFAULT_Y = -0.0461807549
ROBOTIQ_VISUAL_RIGHT_PAD_DEFAULT_Y = 0.0461807549

BATTERY_SIZE = np.array([0.10, 0.05, 0.04])
BATTERY_MASS = 0.50
BATTERY_CENTER_Z = BATTERY_SIZE[2] / 2.0
BAY_BASE_TOP_Z = 0.0005
BATTERY_BAY_POSITION = np.array([0.45, -0.25, BATTERY_CENTER_Z + BAY_BASE_TOP_Z])
RECYCLE_POSITION = np.array([0.45, 0.25, BATTERY_CENTER_Z])
NEW_BATTERY_POSITION = np.array([0.62, 0.00, BATTERY_CENTER_Z])
BATTERY_BAY_CLEARANCE = 0.005
BATTERY_BAY_WALL_THICKNESS = 0.010
BATTERY_BAY_GUIDE_HEIGHT = 0.010
PRE_INSERTION_CLEARANCE = 0.040
PRE_INSERTION_MIN_BOTTOM_CLEARANCE = 0.020
BAY_TOP_SAFE_BOTTOM_CLEARANCE = 0.040
ENTRY_HOVER_BOTTOM_CLEARANCE = 0.030
OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE = BAY_TOP_SAFE_BOTTOM_CLEARANCE
OLD_EXTRACTION_UP_STEP = 0.00018
BAY_CONTACT_PATHS = [
    "/World/BatteryBay/XMinus",
    "/World/BatteryBay/XPlus",
    "/World/BatteryBay/YMinusLeft",
    "/World/BatteryBay/YMinusRight",
    "/World/BatteryBay/YPlusLeft",
    "/World/BatteryBay/YPlusRight",
]
BAY_CONTACT_LABELS = [
    "x_minus",
    "x_plus",
    "y_minus_left",
    "y_minus_right",
    "y_plus_left",
    "y_plus_right",
]
CONTACT_COMPONENT_LABELS = [
    "base",
    "left_finger",
    "right_finger",
    *BAY_CONTACT_LABELS,
]
BAY_BASE_PATH = "/World/BatteryBay/InsertionBase"

# Distance from the Rizon flange to the ROBOTIQ 2F Adaptive proxy fingertip center.
FLANGE_TO_GRIP_POINT_OFFSET = 0.20
APPROACH_CLEARANCE = 0.15
POSITION_TOLERANCE = 0.008
REQUIRED_STABLE_STEPS = 12
STATE_TIMEOUT_STEPS = 900
STATE_TIMEOUT_BY_STATE = {
    "extract_old": 1400,
    "force_insert_new": 1400,
}
# The lab gripper was measured at about 9 cm maximum opening, so the current
# model is treated as a Robotiq 2F-85.  The battery and fingertip geometry are
# still not final, so the collision pads remain parameterized.
GRIPPER_OPEN_APERTURE = 0.085
GRIPPER_FAST_APERTURE = 0.060
GRIPPER_CLOSED_APERTURE = 0.030
FINGER_THICKNESS = 0.012
# The collision proxy represents the replaceable fingertip pads, not the full
# adaptive linkage.  Keeping this shorter than the 40 mm battery height lets the
# gripper hold the upper side faces while the battery bottom seats in the bay,
# which matches a realistic access-slot design and avoids impossible fingertip
# penetration into the battery box.
FINGER_LENGTH = 0.030
FINGER_WIDTH = 0.04
GRIPPER_PALM_LOCAL_Z = 0.165
GRIPPER_STEM_LOCAL_Z = 0.080
GRIPPER_MOUNT_LOCAL_Z = 0.022
GRIPPER_SLIDE_LOCAL_Z = 0.035
GRIPPER_COMMAND_STEPS = 90
GRIPPER_ALIGN_STEPS = 30
ROBOTIQ_2F85_MIN_WIDTH = 0.0
ROBOTIQ_2F85_MAX_WIDTH = 0.085
ROBOTIQ_2F85_DEFAULT_SPEED = 0.020
ROBOTIQ_2F85_DEFAULT_FORCE = 40.0
ROBOTIQ_2F85_MAX_COMMAND_FORCE = 235.0
ROBOTIQ_INTERFACE_WIDTH_TOLERANCE = 0.001
ROBOTIQ_PAD_CONTACT_AREA = FINGER_WIDTH * FINGER_LENGTH
ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT = 1.2
ROBOTIQ_GRASP_WIDTH_MARGIN = 0.010
GRASP_SLIP_MAX_SAFE = 0.006
BATTERY_SEATED_Z_TOLERANCE = 0.001
BATTERY_SEATED_XY_TOLERANCE = 0.001
BATTERY_SEATED_YAW_TOLERANCE = np.deg2rad(0.5)
BATTERY_CLOSED_LOOP_TOLERANCE = 0.0015
BATTERY_CLOSED_LOOP_STABLE_STEPS = 12
BATTERY_CLOSED_LOOP_MAX_STEP = 0.003
BATTERY_YAW_TOLERANCE = np.deg2rad(0.2)
BATTERY_YAW_MAX_STEP = np.deg2rad(1.0)
AXIAL_FORCE_TARGET = 5.0
AXIAL_FORCE_TOLERANCE = 2.0
AXIAL_FORCE_FILTER_ALPHA = 0.10
AXIAL_FORCE_STABLE_STEPS = 5
AXIAL_FORCE_MAX_SAFE = 30.0
AXIAL_FREE_SPACE_MAX_DOWN_STEP = 0.00010
AXIAL_CONTACT_MAX_DOWN_STEP = 0.000010
AXIAL_ADMITTANCE_MAX_UP_STEP = 0.00015
AXIAL_ADMITTANCE_MASS = 2.0
AXIAL_ADMITTANCE_DAMPING = 80.0
AXIAL_ADMITTANCE_STIFFNESS = 0.0
AXIAL_ADMITTANCE_DT = 1.0 / 60.0
AXIAL_ADMITTANCE_MAX_VELOCITY = 0.006
AXIAL_ADMITTANCE_MAX_STEP = 0.00012
AXIAL_ADMITTANCE_FORCE_DEADBAND = 0.15
AXIAL_FIRST_CONTACT_THRESHOLD = 0.50
AXIAL_FIRST_CONTACT_TRANSITION_STEPS = 10
AXIAL_FIRST_CONTACT_UNLOAD_THRESHOLD = 8.0
AXIAL_FIRST_CONTACT_UP_STEP = 0.00004
GRIPPER_BAY_CONTACT_MAX_SAFE = 1.0
OLD_EXTRACTION_MAX_CENTER_ERROR = 0.003
# Measured deterministic XY displacement caused by opening the physical fingers.
# The pre-release target is biased in the opposite direction so that the battery
# settles at the bay center after contact forces disappear.
NEW_BATTERY_RELEASE_SHIFT = np.zeros(2)
INSERTION_ENTRY_BIAS = np.zeros(2)

# The flange local +Z points down in the world at this orientation.
TOOL_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))


def tool_position_for_object(object_center: np.ndarray, clearance: float = 0.0) -> np.ndarray:
    """Return flange position with the fingertip center at the object center."""
    result = object_center.copy()
    result[2] += FLANGE_TO_GRIP_POINT_OFFSET + clearance
    return result


def xy_perturbation_mm(values: tuple[float, float]) -> np.ndarray:
    """Return a 3D position offset from a 2D millimeter perturbation."""
    return np.array([values[0], values[1], 0.0], dtype=float) * 0.001


def yaw_orientation(degrees: float) -> np.ndarray:
    """Return a world orientation quaternion with only a yaw perturbation."""
    return euler_angles_to_quat(np.array([0.0, 0.0, np.deg2rad(degrees)]))


def print_regression_configuration() -> None:
    print(
        "Regression configuration: "
        f"old_xy_mm={tuple(ARGS.old_battery_xy_mm)}, "
        f"new_xy_mm={tuple(ARGS.new_battery_xy_mm)}, "
        f"old_yaw_deg={ARGS.old_battery_yaw_deg:.3f}, "
        f"new_yaw_deg={ARGS.new_battery_yaw_deg:.3f}, "
        f"battery_mass={ARGS.battery_mass:.3f} kg, "
        f"friction_scale={ARGS.friction_scale:.3f}"
    )


def battery_model_summary() -> dict[str, float]:
    """Return the active battery/bay parameters used by the controller.

    Step 19 keeps the battery as a parameterized cuboid because the final UAV
    and battery pack are not fixed yet.  Centralizing these values in one
    summary makes the simulation assumptions explicit and gives a checklist for
    replacing the model with a real battery CAD/measurement set later.
    """
    return {
        "battery_length_m": float(BATTERY_SIZE[0]),
        "battery_width_m": float(BATTERY_SIZE[1]),
        "battery_height_m": float(BATTERY_SIZE[2]),
        "battery_mass_kg": float(ARGS.battery_mass),
        "bay_clearance_m": float(BATTERY_BAY_CLEARANCE),
        "bay_guide_height_m": float(BATTERY_BAY_GUIDE_HEIGHT),
        "preentry_bottom_clearance_m": float(ENTRY_HOVER_BOTTOM_CLEARANCE),
        "old_extraction_bottom_clearance_m": float(OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE),
        "seat_xy_tolerance_m": float(BATTERY_SEATED_XY_TOLERANCE),
        "seat_z_tolerance_m": float(BATTERY_SEATED_Z_TOLERANCE),
        "seat_yaw_tolerance_rad": float(BATTERY_SEATED_YAW_TOLERANCE),
        "grasp_slip_limit_m": float(GRASP_SLIP_MAX_SAFE),
    }


def quaternion_yaw(quaternion: np.ndarray) -> float:
    """Return world-frame yaw from a scalar-first quaternion."""
    w, x, y, z = quaternion
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def battery_bay_clearance_xy(position: np.ndarray, quaternion: np.ndarray) -> tuple[float, float, float]:
    """Return minimum XY clearance from the battery footprint to the bay guide walls.

    The bay is axis-aligned.  The battery can have a small yaw error, so the
    projected half extents are computed from the current yaw rather than using
    only the nominal cuboid dimensions.
    """
    yaw = quaternion_yaw(quaternion)
    c = abs(float(np.cos(yaw)))
    s = abs(float(np.sin(yaw)))
    half_x = 0.5 * BATTERY_SIZE[0]
    half_y = 0.5 * BATTERY_SIZE[1]
    projected_half_x = c * half_x + s * half_y
    projected_half_y = s * half_x + c * half_y
    inner_x = half_x + BATTERY_BAY_CLEARANCE
    inner_y = half_y + BATTERY_BAY_CLEARANCE
    delta = np.asarray(position[:2]) - BATTERY_BAY_POSITION[:2]
    clearance_x = inner_x - abs(float(delta[0])) - projected_half_x
    clearance_y = inner_y - abs(float(delta[1])) - projected_half_y
    return min(clearance_x, clearance_y), clearance_x, clearance_y


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply scalar-first quaternions."""
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def nominal_contact_arm(label: str) -> np.ndarray:
    """Return a nominal contact moment arm in the battery local frame.

    Isaac's aggregate contact-force matrix used here gives force components but
    not per-contact positions.  For step-19 diagnostics we therefore estimate an
    equivalent wrench from known bay/finger geometry and the battery center.
    This is a diagnostic approximation, not a replacement for a real 6-axis
    force/torque sensor.
    """
    half_x = BATTERY_SIZE[0] / 2.0
    half_y = BATTERY_SIZE[1] / 2.0
    half_z = BATTERY_SIZE[2] / 2.0
    if label == "base":
        return np.array([0.0, 0.0, -half_z])
    if label == "left_finger":
        return np.array([0.0, half_y, 0.0])
    if label == "right_finger":
        return np.array([0.0, -half_y, 0.0])
    if label == "x_minus":
        return np.array([-half_x, 0.0, 0.0])
    if label == "x_plus":
        return np.array([half_x, 0.0, 0.0])
    if label.startswith("y_minus"):
        x_sign = -1.0 if label.endswith("left") else 1.0
        return np.array([x_sign * 0.5 * half_x, -half_y, 0.0])
    if label.startswith("y_plus"):
        x_sign = -1.0 if label.endswith("left") else 1.0
        return np.array([x_sign * 0.5 * half_x, half_y, 0.0])
    return np.zeros(3)


def limited_upright_correction(quaternion: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    """Return a bounded world-frame rotation that drives an object to identity orientation."""
    normalized = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    error = np.array([normalized[0], -normalized[1], -normalized[2], -normalized[3]])
    if error[0] < 0.0:
        error = -error
    angle = 2.0 * float(np.arccos(np.clip(error[0], -1.0, 1.0)))
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), 0.0
    axis_norm = float(np.linalg.norm(error[1:]))
    if axis_norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), angle
    step = min(angle, max_angle)
    axis = error[1:] / axis_norm
    return np.concatenate(([np.cos(step / 2.0)], axis * np.sin(step / 2.0))), angle


def add_demo_lighting() -> None:
    """Add bright neutral lighting focused on the gripper workspace."""
    stage = get_current_stage()
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(700.0)
    dome.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))

    key = UsdLux.SphereLight.Define(stage, "/World/Lights/GripperKey")
    key.CreateIntensityAttr(35000.0)
    key.CreateRadiusAttr(0.25)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    SingleXFormPrim("/World/Lights/GripperKey").set_world_pose(
        position=np.array([0.75, -0.15, 0.95])
    )

    fill = UsdLux.SphereLight.Define(stage, "/World/Lights/GripperFill")
    fill.CreateIntensityAttr(18000.0)
    fill.CreateRadiusAttr(0.20)
    fill.CreateColorAttr(Gf.Vec3f(0.85, 0.92, 1.0))
    SingleXFormPrim("/World/Lights/GripperFill").set_world_pose(
        position=np.array([0.15, 0.35, 0.60])
    )


def add_battery_bay_guides(world: World) -> None:
    """Build a collision-enabled bay with finger access slots and configured clearance."""
    color = np.array([0.18, 0.22, 0.28])
    cx, cy, _ = BATTERY_BAY_POSITION
    wall = BATTERY_BAY_WALL_THICKNESS
    height = BATTERY_BAY_GUIDE_HEIGHT
    inner_x = BATTERY_SIZE[0] / 2.0 + BATTERY_BAY_CLEARANCE
    inner_y = BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE

    # A named physical bottom plate provides an unambiguous axial-force
    # channel.  Its top surface is flush with z=0, matching the old ground
    # support without changing the nominal battery pose.
    world.scene.add(
        FixedCuboid(
            prim_path=BAY_BASE_PATH,
            name="battery_bay_insertion_base",
            position=np.array([cx, cy, BAY_BASE_TOP_Z - 0.002]),
            scale=np.array([0.14, 0.09, 0.004]),
            color=np.array([0.22, 0.22, 0.25]),
        )
    )

    # End guides constrain X translation and yaw while remaining clear of the
    # fingers, which approach the battery from the +/-Y sides.
    for label, sign in (("XMinus", -1.0), ("XPlus", 1.0)):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/BatteryBay/{label}",
                name=f"bay_{label.lower()}",
                position=np.array([cx + sign * (inner_x + wall / 2.0), cy, height / 2.0]),
                scale=np.array([wall, 2.0 * inner_y + 2.0 * wall, height]),
                color=color,
            )
        )

    # Split side guides leave a central 50 mm access slot for the two fingers.
    corner_length = 0.022
    corner_x = inner_x - corner_length / 2.0
    for side_label, y_sign in (("YMinus", -1.0), ("YPlus", 1.0)):
        for end_label, x_sign in (("Left", -1.0), ("Right", 1.0)):
            label = f"{side_label}{end_label}"
            world.scene.add(
                FixedCuboid(
                    prim_path=f"/World/BatteryBay/{label}",
                    name=f"bay_{label.lower()}",
                    position=np.array(
                        [cx + x_sign * corner_x, cy + y_sign * (inner_y + wall / 2.0), height / 2.0]
                    ),
                    scale=np.array([corner_length, wall, height]),
                    color=color,
                )
            )


def set_battery_bay_collisions(enabled: bool) -> None:
    root = get_current_stage().GetPrimAtPath("/World/BatteryBay")
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)


def add_visual_cylinder(
    prim_path: str,
    local_translation: np.ndarray,
    radius: float,
    height: float,
    color: np.ndarray,
    local_orientation: np.ndarray | None = None,
) -> SingleXFormPrim:
    """Create a physics-free cylinder parented under the flange."""
    stage = get_current_stage()
    cylinder = UsdGeom.Cylinder.Define(stage, prim_path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateAxisAttr(UsdGeom.Tokens.z)
    cylinder.CreateDisplayColorAttr([Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))])
    prim = SingleXFormPrim(prim_path)
    prim.set_local_pose(
        translation=local_translation,
        orientation=local_orientation if local_orientation is not None else np.array([1.0, 0.0, 0.0, 0.0]),
    )
    return prim


def set_prim_visible(prim_path: str, visible: bool) -> None:
    prim = get_current_stage().GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    imageable = UsdGeom.Imageable(prim)
    imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


def add_robotiq_visual_model() -> None:
    """Attach the imported Robotiq 2F-85 USD as a physics-free visual shell."""
    if not LOCAL_ROBOTIQ_2F85_USD_PATH.exists():
        carb.log_warn(f"Robotiq 2F-85 visual USD not found: {LOCAL_ROBOTIQ_2F85_USD_PATH}")
        return
    add_reference_to_stage(str(LOCAL_ROBOTIQ_2F85_USD_PATH), PHYSICAL_GRIPPER_ROOT_PATH)
    SingleXFormPrim(PHYSICAL_GRIPPER_ROOT_PATH).set_local_pose(
        translation=np.array([0.0, 0.0, 0.075]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    root = get_current_stage().GetPrimAtPath(PHYSICAL_GRIPPER_ROOT_PATH)
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)


class Robotiq2F85CommandInterface:
    """Minimal command surface shared by simulation and future hardware backends."""

    backend_name = "abstract"

    def command_open(self, speed: float = ROBOTIQ_2F85_DEFAULT_SPEED, force: float = ROBOTIQ_2F85_DEFAULT_FORCE) -> None:
        raise NotImplementedError

    def command_close(self, speed: float = ROBOTIQ_2F85_DEFAULT_SPEED, force: float = ROBOTIQ_2F85_DEFAULT_FORCE) -> None:
        raise NotImplementedError

    def move_to_width(
        self,
        width: float,
        *,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
        command_name: str = "move_to_width",
    ) -> None:
        raise NotImplementedError

    def interface_status(self) -> dict[str, float | int | str | bool]:
        raise NotImplementedError


class RealRobotiq2F85Interface(Robotiq2F85CommandInterface):
    """Placeholder for the future real Robotiq driver backend.

    The project currently has no confirmed fieldbus, port, ROS stack or Modbus
    setup.  Keeping this explicit prevents the simulation proxy from being
    mistaken for a completed hardware interface.
    """

    backend_name = "real_placeholder_not_connected"

    def __init__(self) -> None:
        raise RuntimeError("Real Robotiq 2F-85 hardware interface is not configured in this simulation project")


class PhysicalRobotiq2F85Gripper(Robotiq2F85CommandInterface):
    """Parameterized Robotiq 2F-85 proxy driven by prismatic pad joints.

    The public command methods intentionally mirror the real Robotiq command
    vocabulary: open, close, move-to-width, speed and force.  In this Isaac Sim
    stage they drive simplified collision pads; the imported 2F-85 USD remains
    a visual shell.  This separation keeps the current simulation stable while
    making the future hardware driver replacement explicit.
    """

    backend_name = "isaacsim_prismatic_proxy"

    def __init__(
        self,
        left_finger: DynamicCuboid,
        right_finger: DynamicCuboid,
        stem: SingleXFormPrim,
        palm: SingleXFormPrim,
        left_drive: UsdPhysics.DriveAPI,
        right_drive: UsdPhysics.DriveAPI,
    ) -> None:
        self.left_finger = left_finger
        self.right_finger = right_finger
        self.stem = stem
        self.palm = palm
        self.left_drive = left_drive
        self.right_drive = right_drive
        self.aperture = GRIPPER_OPEN_APERTURE
        self.target_aperture = GRIPPER_OPEN_APERTURE
        self.commanded_speed = ROBOTIQ_2F85_DEFAULT_SPEED
        self.commanded_force = ROBOTIQ_2F85_DEFAULT_FORCE
        self.active_command = "open"
        self.command_count = 0
        self.max_commanded_force = 0.0
        self.max_commanded_speed = 0.0
        self.max_aperture_step = 0.0
        self.max_estimated_pad_pressure = 0.0
        self.collisions_enabled = False
        self.max_mount_error = 0.0
        self.max_base_mount_error = 0.0
        self.visual_link_default_translations = self._capture_visual_link_translations()
        self.sync_visual_to_aperture()

    def open_step(self) -> None:
        self.command_open()
        self._advance_aperture_toward_target(
            (GRIPPER_OPEN_APERTURE - GRIPPER_CLOSED_APERTURE) / (GRIPPER_COMMAND_STEPS / 2)
        )

    def close_step(self) -> None:
        self.command_close()
        if self.aperture > GRIPPER_FAST_APERTURE:
            delta = (GRIPPER_OPEN_APERTURE - GRIPPER_FAST_APERTURE) / 30.0
        else:
            delta = (GRIPPER_FAST_APERTURE - GRIPPER_CLOSED_APERTURE) / 60.0
        self._advance_aperture_toward_target(delta)

    def command_open(
        self,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
    ) -> None:
        """Command the proxy through the same width/speed/force fields used by hardware."""
        self.move_to_width(GRIPPER_OPEN_APERTURE, speed=speed, force=force, command_name="open")

    def command_close(
        self,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
    ) -> None:
        """Close to the task-specific battery holding width, not to hard zero."""
        self.move_to_width(GRIPPER_CLOSED_APERTURE, speed=speed, force=force, command_name="close")

    def move_to_width(
        self,
        width: float,
        *,
        speed: float = ROBOTIQ_2F85_DEFAULT_SPEED,
        force: float = ROBOTIQ_2F85_DEFAULT_FORCE,
        command_name: str = "move_to_width",
    ) -> None:
        """Set a Robotiq-style width target for the collision proxy.

        Width is clamped to the 2F-85 range.  Force is stored as the command
        intent and used for diagnostics; the current stable proxy still applies
        fixed USD joint drive gains rather than a calibrated motor model.
        """
        target = float(np.clip(width, ROBOTIQ_2F85_MIN_WIDTH, ROBOTIQ_2F85_MAX_WIDTH))
        speed = max(0.0, float(speed))
        force = float(np.clip(force, 0.0, ROBOTIQ_2F85_MAX_COMMAND_FORCE))
        command_changed = (
            command_name != self.active_command
            or abs(target - self.target_aperture) > ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
            or abs(speed - self.commanded_speed) > 1e-6
            or abs(force - self.commanded_force) > 1e-6
        )
        if command_changed:
            self.command_count += 1
        self.active_command = command_name
        self.target_aperture = target
        self.commanded_speed = speed
        self.commanded_force = force
        self.max_commanded_force = max(self.max_commanded_force, force)
        self.max_commanded_speed = max(self.max_commanded_speed, speed)

    def _advance_aperture_toward_target(self, max_delta: float) -> None:
        error = self.target_aperture - self.aperture
        previous_aperture = self.aperture
        if abs(error) <= max_delta:
            self.aperture = self.target_aperture
        else:
            self.aperture += float(np.sign(error) * max_delta)
        self.max_aperture_step = max(self.max_aperture_step, abs(self.aperture - previous_aperture))
        self._write_drive_targets()

    def _write_drive_targets(self) -> None:
        center_offset = self.aperture / 2.0 + FINGER_THICKNESS / 2.0
        self.left_drive.GetTargetPositionAttr().Set(center_offset)
        self.right_drive.GetTargetPositionAttr().Set(-center_offset)
        self.sync_visual_to_aperture()

    def _capture_visual_link_translations(self) -> dict[str, Gf.Vec3d]:
        translations: dict[str, Gf.Vec3d] = {}
        stage = get_current_stage()
        for path in [*ROBOTIQ_VISUAL_LEFT_PATHS, *ROBOTIQ_VISUAL_RIGHT_PATHS]:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    value = op.Get()
                    translations[path] = Gf.Vec3d(float(value[0]), float(value[1]), float(value[2]))
                    break
        return translations

    def sync_visual_to_aperture(self) -> None:
        """Move the imported Robotiq visual fingers to follow the active proxy aperture.

        The current project still uses hidden box pads for stable contact and
        force sensing, but the visible Robotiq fingers must occupy the same
        contact region.  Otherwise the demo looks like the battery is held by a
        floating blue proxy instead of the gripper.
        """
        stage = get_current_stage()
        center_offset = self.aperture / 2.0 + FINGER_THICKNESS / 2.0
        left_delta = -center_offset - ROBOTIQ_VISUAL_LEFT_PAD_DEFAULT_Y
        right_delta = center_offset - ROBOTIQ_VISUAL_RIGHT_PAD_DEFAULT_Y
        for paths, delta in ((ROBOTIQ_VISUAL_LEFT_PATHS, left_delta), (ROBOTIQ_VISUAL_RIGHT_PATHS, right_delta)):
            for path in paths:
                default_translation = self.visual_link_default_translations.get(path)
                if default_translation is None:
                    continue
                prim = stage.GetPrimAtPath(path)
                if not prim.IsValid():
                    continue
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                        op.Set(Gf.Vec3d(default_translation[0], default_translation[1] + delta, default_translation[2]))
                        break

    def is_width_reached(self) -> bool:
        return abs(self.aperture - self.target_aperture) <= ROBOTIQ_INTERFACE_WIDTH_TOLERANCE

    def is_holding_width(self) -> bool:
        return self.aperture <= GRIPPER_CLOSED_APERTURE + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE

    def is_grasping_battery(self, battery: DynamicCuboid) -> bool:
        battery_position, _ = battery.get_world_pose()
        tool_center, _, _ = self.get_tool_center()
        lateral_offset = float(np.linalg.norm((battery_position - tool_center)[:2]))
        width_ready = self.aperture <= BATTERY_SIZE[1] + ROBOTIQ_GRASP_WIDTH_MARGIN
        return bool(self.collisions_enabled and width_ready and lateral_offset <= 0.020)

    def estimate_pad_pressure(self, pad_reaction_force: float) -> float:
        pressure = float(pad_reaction_force / max(2.0 * ROBOTIQ_PAD_CONTACT_AREA, 1e-9))
        self.max_estimated_pad_pressure = max(self.max_estimated_pad_pressure, pressure)
        return pressure

    def tcp_offset_from_flange(self) -> np.ndarray:
        return np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])

    def mounting_summary(self) -> dict[str, float]:
        return {
            "flange_to_tcp_z_m": FLANGE_TO_GRIP_POINT_OFFSET,
            "palm_local_z_m": GRIPPER_PALM_LOCAL_Z,
            "stem_local_z_m": GRIPPER_STEM_LOCAL_Z,
            "mount_local_z_m": GRIPPER_MOUNT_LOCAL_Z,
            "pad_width_m": FINGER_WIDTH,
            "pad_thickness_m": FINGER_THICKNESS,
            "pad_length_m": FINGER_LENGTH,
            "pad_contact_area_m2": ROBOTIQ_PAD_CONTACT_AREA,
            "nominal_pad_mu": ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT,
        }

    def interface_status(self) -> dict[str, float | int | str | bool]:
        return {
            "backend": self.backend_name,
            "command": self.active_command,
            "target_width_m": self.target_aperture,
            "actual_width_m": self.aperture,
            "speed_m_s": self.commanded_speed,
            "force_n": self.commanded_force,
            "max_force_n": self.max_commanded_force,
            "max_speed_m_s": self.max_commanded_speed,
            "max_width_step_m": self.max_aperture_step,
            "max_pad_pressure_pa": self.max_estimated_pad_pressure,
            "width_reached": self.is_width_reached(),
            "holding_width": self.is_holding_width(),
            "command_count": self.command_count,
        }

    def set_collisions_enabled(self, enabled: bool) -> None:
        for finger_path in (LEFT_FINGER_PATH, RIGHT_FINGER_PATH):
            root = get_current_stage().GetPrimAtPath(finger_path)
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)
        self.collisions_enabled = enabled

    @staticmethod
    def get_tool_center() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        rotation = quats_to_rot_matrices(flange_orientation)
        tool_center = flange_position + rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
        return tool_center, flange_orientation, rotation

    def sync_to_flange(self) -> None:
        tool_center, _, rotation = self.get_tool_center()
        flange_position, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
        expected_palm = flange_position + rotation @ np.array([0.0, 0.0, GRIPPER_PALM_LOCAL_Z])
        palm_position, _ = self.palm.get_world_pose()
        self.max_base_mount_error = max(
            self.max_base_mount_error, float(np.linalg.norm(palm_position - expected_palm))
        )
        left_position, _ = self.left_finger.get_world_pose()
        right_position, _ = self.right_finger.get_world_pose()
        self.max_mount_error = max(
            self.max_mount_error,
            float(np.linalg.norm((left_position + right_position) / 2.0 - tool_center)),
        )

    def print_fingertip_diagnostics(self, label: str, battery: DynamicCuboid) -> None:
        battery_position, _ = battery.get_world_pose()
        left_position, _ = self.left_finger.get_world_pose()
        right_position, _ = self.right_finger.get_world_pose()
        separation = float(np.linalg.norm(left_position - right_position))
        print(
            f"  {label}: left={np.round(left_position, 4)}, "
            f"right={np.round(right_position, 4)}, battery={np.round(battery_position, 4)}, "
            f"tip separation={separation * 1000.0:.1f} mm"
        )


class BatterySwapController:
    """Deterministic old-battery removal and new-battery insertion state machine."""

    def __init__(
        self,
        robot: Robot,
        gripper: PhysicalRobotiq2F85Gripper,
        old_battery: DynamicCuboid,
        new_battery: DynamicCuboid,
        old_bay_contact_view: RigidContactView,
        bay_contact_view: RigidContactView,
        gripper_bay_contact_view: RigidContactView,
    ) -> None:
        self.robot = robot
        self.gripper = gripper
        self.old_battery = old_battery
        self.new_battery = new_battery
        self.old_bay_contact_view = old_bay_contact_view
        self.bay_contact_view = bay_contact_view
        self.gripper_bay_contact_view = gripper_bay_contact_view
        self.max_old_extraction_lateral_force = 0.0
        self.max_lateral_bay_force = 0.0
        self.max_axial_bay_force = 0.0
        self.max_gripper_bay_force = 0.0
        self.max_component_force_norm = {label: 0.0 for label in CONTACT_COMPONENT_LABELS}
        self.max_component_lateral_force = {label: 0.0 for label in CONTACT_COMPONENT_LABELS}
        self.max_equivalent_environment_force = 0.0
        self.max_equivalent_environment_torque = 0.0
        self.max_estimated_tool_pad_force = 0.0
        self.max_estimated_tool_pad_torque = 0.0
        self.max_estimated_pad_pressure = 0.0
        self.max_grasp_slip = 0.0
        self.max_old_grasp_slip = 0.0
        self.max_new_grasp_slip = 0.0
        self.grasp_slip_reference: np.ndarray | None = None
        self.gripper_bay_contact_steps = 0
        self.min_old_extraction_clearance = float("inf")
        self.min_new_insertion_clearance = float("inf")
        self.lateral_contact_steps = 0
        self.filtered_axial_force = 0.0
        self.axial_trace_rows: list[dict[str, float | int | bool]] = []
        self.contact_breakdown_rows: list[dict[str, float | int | bool]] = []
        self.last_insert_battery_z: float | None = None
        self.axial_first_contact_seen = False
        self.axial_first_contact_steps = 0
        self.axial_admittance_position = 0.0
        self.axial_admittance_velocity = 0.0
        self.max_axial_admittance_velocity = 0.0
        self.max_axial_admittance_step = 0.0
        self.max_axial_force_error = 0.0
        self.axial_admittance_energy = 0.0
        solver_config = load_supported_lula_kinematics_solver_config(LULA_ROBOT_NAME)
        if solver_config is None:
            raise RuntimeError(f"Isaac Sim has no Lula kinematics configuration for {LULA_ROBOT_NAME}")

        lula_solver = LulaKinematicsSolver(**solver_config)
        self.ik = ArticulationKinematicsSolver(robot, lula_solver, END_EFFECTOR_FRAME)
        self.controller = robot.get_articulation_controller()

        self.targets = {
            "approach_old": tool_position_for_object(BATTERY_BAY_POSITION, APPROACH_CLEARANCE),
            "descend_old": tool_position_for_object(BATTERY_BAY_POSITION),
            "lift_old": tool_position_for_object(BATTERY_BAY_POSITION, APPROACH_CLEARANCE),
            "transfer_old": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "descend_recycle": tool_position_for_object(RECYCLE_POSITION, 0.002),
            "retreat_recycle": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "approach_new": tool_position_for_object(NEW_BATTERY_POSITION, APPROACH_CLEARANCE),
            "descend_new": tool_position_for_object(NEW_BATTERY_POSITION),
            "lift_new": tool_position_for_object(NEW_BATTERY_POSITION, APPROACH_CLEARANCE),
            "transfer_new": tool_position_for_object(BATTERY_BAY_POSITION, PRE_INSERTION_CLEARANCE),
            "descend_bay": tool_position_for_object(BATTERY_BAY_POSITION, PRE_INSERTION_CLEARANCE),
            "retreat_bay": tool_position_for_object(BATTERY_BAY_POSITION, APPROACH_CLEARANCE),
        }
        self.MOTION_STATES = set(self.targets)
        self.sequence = [
            "approach_old",
            "descend_old",
            "align_old",
            "close_old",
            "extract_old",
            "lift_old",
            "transfer_old",
            "correct_old_recycle",
            "descend_recycle",
            "open_old",
            "retreat_recycle",
            "approach_new",
            "descend_new",
            "align_new",
            "close_new",
            "lift_new",
            "transfer_new",
            "pre_entry_align_new",
            "force_insert_new",
            "open_new",
            "retreat_bay",
            "done",
        ]
        self.index = 0
        self.steps_in_state = 0
        self.stable_steps = 0
        self.ik_failures = 0
        self.failed = False
        self.failure_reason = ""
        self.grasp_offset = np.zeros(3)
        print(f"STATE -> {self.state}")

    def _active_battery(self) -> DynamicCuboid:
        return self.old_battery if self.state.endswith("old") or self.state in {
            "extract_old", "lift_old", "transfer_old", "descend_recycle", "correct_old_recycle", "open_old"
        } else self.new_battery

    def _pick_position(self) -> np.ndarray:
        return BATTERY_BAY_POSITION if "old" in self.state else NEW_BATTERY_POSITION

    @property
    def state(self) -> str:
        return self.sequence[self.index]

    @property
    def done(self) -> bool:
        return self.state == "done"

    def _advance(self) -> None:
        self.index += 1
        self.steps_in_state = 0
        self.stable_steps = 0
        if self.state == "approach_new":
            self.bay_contact_view.initialize()
            print("  new-battery contact view initialized for constrained insertion")
        if self.state == "extract_old":
            self.lateral_contact_steps = 0
        if self.state == "force_insert_new":
            self.filtered_axial_force = 0.0
            self.lateral_contact_steps = 0
            self.last_insert_battery_z = None
            self.axial_first_contact_seen = False
            self.axial_first_contact_steps = 0
            self.axial_admittance_position = 0.0
            self.axial_admittance_velocity = 0.0
        print(f"STATE -> {self.state}")

    def _fail(self, reason: str) -> None:
        self.failed = True
        self.failure_reason = reason
        carb.log_error(reason)

    def _battery_tool_offset(self, battery: DynamicCuboid) -> np.ndarray:
        battery_position, _ = battery.get_world_pose()
        tool_center, _, _ = self.gripper.get_tool_center()
        return battery_position - tool_center

    def _reset_grasp_slip_reference(self, battery: DynamicCuboid) -> None:
        self.grasp_slip_reference = self._battery_tool_offset(battery)

    def _update_grasp_slip(self, battery: DynamicCuboid) -> None:
        if self.grasp_slip_reference is None:
            return
        slip = float(np.linalg.norm(self._battery_tool_offset(battery) - self.grasp_slip_reference))
        self.max_grasp_slip = max(self.max_grasp_slip, slip)
        if battery is self.old_battery:
            self.max_old_grasp_slip = max(self.max_old_grasp_slip, slip)
        if battery is self.new_battery:
            self.max_new_grasp_slip = max(self.max_new_grasp_slip, slip)
        if slip > GRASP_SLIP_MAX_SAFE:
            self._fail(f"Battery slipped in gripper by {slip * 1000.0:.2f} mm")

    @staticmethod
    def battery_seating_status(position: np.ndarray, orientation: np.ndarray) -> dict[str, float | bool]:
        xy_error = float(np.linalg.norm(position[:2] - BATTERY_BAY_POSITION[:2]))
        z_error = abs(float(position[2] - BATTERY_BAY_POSITION[2]))
        yaw_error = abs(float(quaternion_yaw(orientation)))
        bottom_height = float(position[2] - BATTERY_CENTER_Z)
        seated = (
            xy_error <= BATTERY_SEATED_XY_TOLERANCE
            and z_error <= BATTERY_SEATED_Z_TOLERANCE
            and yaw_error <= BATTERY_SEATED_YAW_TOLERANCE
        )
        return {
            "xy_error_m": xy_error,
            "z_error_m": z_error,
            "yaw_error_rad": yaw_error,
            "bottom_height_m": bottom_height,
            "seated": seated,
        }

    def write_axial_trace(self, path: Path) -> None:
        if not self.axial_trace_rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.axial_trace_rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.axial_trace_rows)

    def write_contact_breakdown_trace(self, path: Path) -> None:
        if not self.contact_breakdown_rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.contact_breakdown_rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.contact_breakdown_rows)

    def _contact_breakdown(
        self,
        force_matrix: np.ndarray,
        battery_position: np.ndarray,
        battery_orientation: np.ndarray,
    ) -> dict[str, float]:
        """Update and return component force/wrench diagnostics for the new battery."""
        rotation = quats_to_rot_matrices(battery_orientation)
        component_forces: dict[str, np.ndarray] = {}
        for index, label in enumerate(CONTACT_COMPONENT_LABELS):
            component_forces[label] = np.asarray(force_matrix[index], dtype=float)

        for label, force in component_forces.items():
            self.max_component_force_norm[label] = max(
                self.max_component_force_norm[label], float(np.linalg.norm(force))
            )
            self.max_component_lateral_force[label] = max(
                self.max_component_lateral_force[label], float(np.linalg.norm(force[:2]))
            )

        environment_labels = ["base", *BAY_CONTACT_LABELS]
        finger_labels = ["left_finger", "right_finger"]
        environment_force = np.zeros(3)
        environment_torque = np.zeros(3)
        finger_force_on_battery = np.zeros(3)
        finger_torque_on_battery = np.zeros(3)
        for label in environment_labels:
            force = component_forces[label]
            arm = rotation @ nominal_contact_arm(label)
            environment_force += force
            environment_torque += np.cross(arm, force)
        for label in finger_labels:
            force = component_forces[label]
            arm = rotation @ nominal_contact_arm(label)
            finger_force_on_battery += force
            finger_torque_on_battery += np.cross(arm, force)

        # Reaction estimate applied to the gripper pads.  It is useful for
        # controller design but remains an approximation because the current
        # model uses proxy pads rather than the full Robotiq closed-chain drive.
        estimated_tool_force = -finger_force_on_battery
        estimated_tool_torque = -finger_torque_on_battery
        environment_force_norm = float(np.linalg.norm(environment_force))
        environment_torque_norm = float(np.linalg.norm(environment_torque))
        tool_force_norm = float(np.linalg.norm(estimated_tool_force))
        tool_torque_norm = float(np.linalg.norm(estimated_tool_torque))
        self.max_equivalent_environment_force = max(
            self.max_equivalent_environment_force, environment_force_norm
        )
        self.max_equivalent_environment_torque = max(
            self.max_equivalent_environment_torque, environment_torque_norm
        )
        self.max_estimated_tool_pad_force = max(self.max_estimated_tool_pad_force, tool_force_norm)
        self.max_estimated_tool_pad_torque = max(
            self.max_estimated_tool_pad_torque, tool_torque_norm
        )

        result: dict[str, float] = {
            "environment_force_x_n": float(environment_force[0]),
            "environment_force_y_n": float(environment_force[1]),
            "environment_force_z_n": float(environment_force[2]),
            "environment_force_norm_n": environment_force_norm,
            "environment_torque_x_nm": float(environment_torque[0]),
            "environment_torque_y_nm": float(environment_torque[1]),
            "environment_torque_z_nm": float(environment_torque[2]),
            "environment_torque_norm_nm": environment_torque_norm,
            "estimated_tool_pad_force_x_n": float(estimated_tool_force[0]),
            "estimated_tool_pad_force_y_n": float(estimated_tool_force[1]),
            "estimated_tool_pad_force_z_n": float(estimated_tool_force[2]),
            "estimated_tool_pad_force_norm_n": tool_force_norm,
            "estimated_tool_pad_torque_x_nm": float(estimated_tool_torque[0]),
            "estimated_tool_pad_torque_y_nm": float(estimated_tool_torque[1]),
            "estimated_tool_pad_torque_z_nm": float(estimated_tool_torque[2]),
            "estimated_tool_pad_torque_norm_nm": tool_torque_norm,
        }
        for label, force in component_forces.items():
            result[f"{label}_force_x_n"] = float(force[0])
            result[f"{label}_force_y_n"] = float(force[1])
            result[f"{label}_force_z_n"] = float(force[2])
            result[f"{label}_force_norm_n"] = float(np.linalg.norm(force))
            result[f"{label}_lateral_force_n"] = float(np.linalg.norm(force[:2]))
        return result

    def _append_contact_breakdown_trace(
        self,
        *,
        contact_breakdown: dict[str, float],
        battery_position: np.ndarray,
        battery_orientation: np.ndarray,
        battery_bottom: float,
        clearance: float,
        clearance_x: float,
        clearance_y: float,
        raw_axial_force: float,
        lateral_force: float,
    ) -> None:
        if ARGS.trace_contact_breakdown is None:
            return
        row: dict[str, float | int | bool] = {
            "force_insert_step": self.steps_in_state,
            "battery_x_m": float(battery_position[0]),
            "battery_y_m": float(battery_position[1]),
            "battery_z_m": float(battery_position[2]),
            "battery_bottom_m": float(battery_bottom),
            "bottom_clearance_to_guide_mm": float((battery_bottom - BATTERY_BAY_GUIDE_HEIGHT) * 1000.0),
            "raw_axial_force_n": float(raw_axial_force),
            "filtered_axial_force_n": float(self.filtered_axial_force),
            "lateral_force_n": float(lateral_force),
            "clearance_mm": float(clearance * 1000.0),
            "clearance_x_mm": float(clearance_x * 1000.0),
            "clearance_y_mm": float(clearance_y * 1000.0),
            "yaw_deg": float(np.rad2deg(quaternion_yaw(battery_orientation))),
            "first_contact_seen": self.axial_first_contact_seen,
            "first_contact_transition_step": self.axial_first_contact_steps,
        }
        row.update(contact_breakdown)
        self.contact_breakdown_rows.append(row)

    def _append_axial_trace(
        self,
        *,
        raw_axial_force: float,
        lateral_force: float,
        battery_position: np.ndarray,
        battery_orientation: np.ndarray,
        battery_bottom: float,
        clearance: float,
        clearance_x: float,
        clearance_y: float,
        target_flange_z: float,
        force_error: float,
        contact_phase: bool,
        in_force_band: bool,
        stable_steps_before_update: int,
    ) -> None:
        if ARGS.trace_axial_force is None:
            return
        z_velocity = 0.0
        if self.last_insert_battery_z is not None:
            z_velocity = (float(battery_position[2]) - self.last_insert_battery_z) * 60.0
        self.last_insert_battery_z = float(battery_position[2])
        xy_error = float(np.linalg.norm(BATTERY_BAY_POSITION[:2] - battery_position[:2]))
        _, angle_error = limited_upright_correction(battery_orientation, 0.0)
        self.axial_trace_rows.append(
            {
                "force_insert_step": self.steps_in_state,
                "battery_z_m": float(battery_position[2]),
                "battery_bottom_m": float(battery_bottom),
                "bottom_clearance_to_guide_mm": float((battery_bottom - BATTERY_BAY_GUIDE_HEIGHT) * 1000.0),
                "target_flange_z_m": float(target_flange_z),
                "battery_z_velocity_m_s": z_velocity,
                "raw_axial_force_n": float(raw_axial_force),
                "filtered_axial_force_n": float(self.filtered_axial_force),
                "force_error_n": float(force_error),
                "lateral_force_n": float(lateral_force),
                "xy_error_mm": xy_error * 1000.0,
                "angle_error_deg": float(np.rad2deg(angle_error)),
                "yaw_deg": float(np.rad2deg(quaternion_yaw(battery_orientation))),
                "clearance_mm": float(clearance * 1000.0),
                "clearance_x_mm": float(clearance_x * 1000.0),
                "clearance_y_mm": float(clearance_y * 1000.0),
                "contact_phase": contact_phase,
                "first_contact_seen": self.axial_first_contact_seen,
                "first_contact_transition_step": self.axial_first_contact_steps,
                "in_force_band": in_force_band,
                "stable_steps_before_update": stable_steps_before_update,
                "max_axial_force_so_far_n": float(self.max_axial_bay_force),
                "admittance_position_m": float(self.axial_admittance_position),
                "admittance_velocity_m_s": float(self.axial_admittance_velocity),
                "admittance_energy_j": float(self.axial_admittance_energy),
            }
        )

    def _axial_admittance_step(self, force_error: float, contact_phase: bool) -> float:
        """Return a signed Z increment from a discrete mass-damper admittance model.

        Positive step means unloading upward; negative step means inserting
        downward.  The input force_error follows the existing convention:
        target_force - measured_force.  Therefore positive error commands
        continued downward insertion, and negative error commands upward
        unloading.
        """
        effective_error = 0.0 if abs(force_error) <= AXIAL_ADMITTANCE_FORCE_DEADBAND else force_error
        desired_direction_force = -effective_error
        restoring_force = -AXIAL_ADMITTANCE_STIFFNESS * self.axial_admittance_position
        damping_force = -AXIAL_ADMITTANCE_DAMPING * self.axial_admittance_velocity
        acceleration = (desired_direction_force + damping_force + restoring_force) / AXIAL_ADMITTANCE_MASS
        self.axial_admittance_velocity += acceleration * AXIAL_ADMITTANCE_DT
        self.axial_admittance_velocity = float(
            np.clip(
                self.axial_admittance_velocity,
                -AXIAL_ADMITTANCE_MAX_VELOCITY,
                AXIAL_ADMITTANCE_MAX_VELOCITY,
            )
        )
        raw_step = self.axial_admittance_velocity * AXIAL_ADMITTANCE_DT
        max_step = AXIAL_ADMITTANCE_MAX_STEP
        if contact_phase:
            max_step = min(max_step, AXIAL_ADMITTANCE_MAX_UP_STEP)
        step = float(np.clip(raw_step, -max_step, max_step))
        if contact_phase and step < 0.0:
            step = max(step, -AXIAL_CONTACT_MAX_DOWN_STEP)
        if not contact_phase and step < 0.0:
            step = max(step, -AXIAL_FREE_SPACE_MAX_DOWN_STEP)
        self.axial_admittance_position += step
        self.max_axial_admittance_velocity = max(
            self.max_axial_admittance_velocity, abs(self.axial_admittance_velocity)
        )
        self.max_axial_admittance_step = max(self.max_axial_admittance_step, abs(step))
        self.max_axial_force_error = max(self.max_axial_force_error, abs(force_error))
        self.axial_admittance_energy += abs(float(effective_error * step))
        return step

    def _check_gripper_bay_contact(self) -> None:
        if self.state not in {
            "descend_old",
            "align_old",
            "close_old",
            "extract_old",
            "descend_bay",
            "correct_new",
            "force_insert_new",
            "open_new",
            "retreat_bay",
        }:
            self.gripper_bay_contact_steps = 0
            return
        force_matrix = np.asarray(
            self.gripper_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        contact_force = float(np.linalg.norm(force_matrix, axis=1).sum())
        self.max_gripper_bay_force = max(self.max_gripper_bay_force, contact_force)
        self.gripper_bay_contact_steps = (
            self.gripper_bay_contact_steps + 1
            if contact_force > GRIPPER_BAY_CONTACT_MAX_SAFE
            else 0
        )
        if self.gripper_bay_contact_steps >= 3:
            self._fail(f"Unsafe gripper-bay contact: {contact_force:.2f} N")

    def step(self) -> None:
        if self.done or self.failed:
            return

        self.steps_in_state += 1
        state_timeout = STATE_TIMEOUT_BY_STATE.get(self.state, STATE_TIMEOUT_STEPS)
        if self.steps_in_state > state_timeout:
            self._fail(f"State '{self.state}' timed out after {state_timeout} steps")
            return
        self._check_gripper_bay_contact()
        if self.failed:
            return
        if self.state in {"extract_old", "lift_old", "transfer_old", "correct_old_recycle", "descend_recycle"}:
            self._update_grasp_slip(self.old_battery)
            if self.failed:
                return
        if self.state in {"lift_new", "transfer_new", "pre_entry_align_new", "force_insert_new"}:
            self._update_grasp_slip(self.new_battery)
            if self.failed:
                return

        if self.state in {"align_old", "align_new"}:
            self.gripper.set_collisions_enabled(False)
            self.gripper.open_step()
            if self.steps_in_state >= GRIPPER_ALIGN_STEPS:
                battery = self._active_battery()
                battery_position, _ = battery.get_world_pose()
                pregrasp_error = float(np.linalg.norm(battery_position[:2] - self._pick_position()[:2]))
                if pregrasp_error > 0.005:
                    self._fail(f"Pre-grasp centering failed: battery shifted {pregrasp_error * 1000.0:.2f} mm")
                    return
                self.gripper.set_collisions_enabled(True)
                print(f"  pre-grasp battery centering error={pregrasp_error * 1000.0:.2f} mm")
                self._advance()
            return

        if self.state in {"close_old", "close_new"}:
            battery = self._active_battery()
            if self.steps_in_state == 1:
                self.gripper.print_fingertip_diagnostics("before close", battery)
            self.gripper.close_step()
            if self.steps_in_state >= GRIPPER_COMMAND_STEPS:
                self.gripper.print_fingertip_diagnostics("after close", battery)
                print(f"  physical finger aperture={self.gripper.aperture * 1000.0:.1f} mm")
                battery_position, _ = battery.get_world_pose()
                tool_center, _, _ = self.gripper.get_tool_center()
                self.grasp_offset = battery_position - tool_center
                self._reset_grasp_slip_reference(battery)
                lateral_offset = float(np.linalg.norm(self.grasp_offset[:2]))
                if lateral_offset > 0.015:
                    self._fail(f"Grasp is off-center by {lateral_offset * 1000.0:.2f} mm")
                    return
                if not self.gripper.is_grasping_battery(battery):
                    self._fail("Robotiq proxy did not report a valid battery grasp after closing")
                    return
                compensation = np.array([self.grasp_offset[0], self.grasp_offset[1], 0.0])
                if self.state == "close_old":
                    self.targets["transfer_old"] -= compensation
                    self.targets["descend_recycle"] -= compensation
                else:
                    self.targets["transfer_new"] -= compensation
                    self.targets["descend_bay"] -= compensation
                print(
                    f"  measured grasp offset={np.round(self.grasp_offset * 1000.0, 2)} mm; "
                    "placement target compensated"
                )
                self._advance()
            return

        if self.state in {"open_old", "open_new"}:
            if self.state == "open_new" and self.steps_in_state == 1:
                # After axial force has stabilized, the battery is seated in the
                # bay.  The proxy fingers are disabled during release so their
                # simplified cuboid geometry does not push the seated battery or
                # the bay walls while opening; real hardware would retract
                # through the designed access slots.
                self.gripper.set_collisions_enabled(False)
            self.gripper.open_step()
            if self.steps_in_state >= GRIPPER_COMMAND_STEPS // 2:
                self._advance()
            return

        if self.state == "extract_old":
            battery_position, battery_orientation = self.old_battery.get_world_pose()
            force_matrix = np.asarray(
                self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_old_extraction_lateral_force = max(
                self.max_old_extraction_lateral_force, lateral_force
            )
            self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
            if self.lateral_contact_steps >= 3:
                self._fail(f"Unsafe sustained side contact during old-battery extraction: {lateral_force:.2f} N")
                return

            battery_bottom = battery_position[2] - BATTERY_CENTER_Z
            battery_center_error = float(np.linalg.norm(battery_position[:2] - BATTERY_BAY_POSITION[:2]))
            old_extraction_clear_height = (
                BATTERY_BAY_GUIDE_HEIGHT + OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE
            )
            if (
                battery_bottom <= old_extraction_clear_height
                and battery_center_error > OLD_EXTRACTION_MAX_CENTER_ERROR
            ):
                self._fail(
                    "Old battery deviated from bay centerline during guided extraction: "
                    f"{battery_center_error * 1000.0:.2f} mm"
                )
                return
            if battery_bottom <= old_extraction_clear_height:
                clearance, clearance_x, clearance_y = battery_bay_clearance_xy(
                    battery_position, battery_orientation
                )
                self.min_old_extraction_clearance = min(
                    self.min_old_extraction_clearance, clearance
                )
            if battery_bottom >= old_extraction_clear_height:
                print(
                    f"  constrained extraction clear; lateral peak="
                    f"{self.max_old_extraction_lateral_force:.2f} N, "
                    f"min clearance={self.min_old_extraction_clearance * 1000.0:.2f} mm, "
                    f"bottom clearance="
                    f"{(battery_bottom - BATTERY_BAY_GUIDE_HEIGHT) * 1000.0:.2f} mm, "
                    f"z={battery_position[2]:.5f} m"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            target = flange_position.copy()
            if lateral_force > 1.0:
                target[:2] += 0.0001 * guide_force_xy / lateral_force
                target[2] += 0.00003
            else:
                xy_error = BATTERY_BAY_POSITION[:2] - battery_position[:2]
                xy_norm = float(np.linalg.norm(xy_error))
                if xy_norm > 0.00012:
                    xy_error *= 0.00012 / xy_norm
                target[:2] += xy_error
                target[2] += OLD_EXTRACTION_UP_STEP
            if self.steps_in_state % 60 == 0:
                print(
                    f"  constrained extraction: lateral={lateral_force:.2f} N, "
                    f"battery z={battery_position[2]:.5f} m"
                )
            upright_delta, _ = limited_upright_correction(
                battery_orientation, 0.50 * BATTERY_YAW_MAX_STEP
            )
            target_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=target,
                target_orientation=target_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during constrained old-battery extraction")
                return
            self.ik_failures = 0
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(action.joint_positions - current, -0.0010, 0.0010)
            self.controller.apply_action(action)
            return

        if self.state == "correct_old_recycle":
            battery_position, battery_orientation = self.old_battery.get_world_pose()
            position_error = RECYCLE_POSITION[:2] - battery_position[:2]
            xy_error = float(np.linalg.norm(position_error))
            upright_delta, angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            self.stable_steps = (
                self.stable_steps + 1
                if xy_error <= BATTERY_CLOSED_LOOP_TOLERANCE
                and angle_error <= BATTERY_YAW_TOLERANCE
                else 0
            )
            if self.steps_in_state % 60 == 0:
                print(
                    f"  old recycle correction: xy={xy_error * 1000.0:.2f} mm, "
                    f"3D angle={np.rad2deg(angle_error):.2f} deg, z={battery_position[2]:.5f} m"
                )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    f"  old battery recycle alignment: xy={xy_error * 1000.0:.2f} mm, "
                    f"3D angle={np.rad2deg(angle_error):.2f} deg"
                )
                self._advance()
                return
            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            position_norm = float(np.linalg.norm(position_error))
            if position_norm > 0.0005:
                position_error *= 0.0005 / position_norm
            target = flange_position.copy()
            target[:2] += position_error
            target_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=target,
                target_orientation=target_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during old-battery recycle alignment")
                return
            self.ik_failures = 0
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(action.joint_positions - current, -0.003, 0.003)
            self.controller.apply_action(action)
            return

        if self.state == "correct_new":
            # Correct the carried battery itself immediately before release.  The
            # one-shot grasp-offset compensation above cannot observe relative
            # slip accumulated during transfer and descent.
            battery_position, battery_orientation = self.new_battery.get_world_pose()
            battery_yaw = quaternion_yaw(battery_orientation)
            upright_delta, battery_angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            pre_release_target = (
                BATTERY_BAY_POSITION[:2] + INSERTION_ENTRY_BIAS - NEW_BATTERY_RELEASE_SHIFT
            )
            battery_error = pre_release_target - battery_position[:2]
            battery_xy_error = float(np.linalg.norm(battery_error))
            force_matrix = np.asarray(
                self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
            self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
            if self.lateral_contact_steps >= 3:
                self._fail(
                    f"Unsafe sustained side contact during insertion alignment: {lateral_force:.2f} N"
                )
                return
            self.stable_steps = (
                self.stable_steps + 1
                if battery_xy_error <= BATTERY_CLOSED_LOOP_TOLERANCE
                and battery_angle_error <= BATTERY_YAW_TOLERANCE
                and battery_position[2] - BATTERY_CENTER_Z
                >= BATTERY_BAY_GUIDE_HEIGHT + PRE_INSERTION_MIN_BOTTOM_CLEARANCE
                else 0
            )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    "  pre-insertion battery closed-loop error="
                    f"{battery_xy_error * 1000.0:.2f} mm; "
                    f"3D angle={np.rad2deg(battery_angle_error):.2f} deg; "
                    f"yaw={np.rad2deg(battery_yaw):.2f} deg; "
                    f"bottom clearance above guide="
                    f"{(battery_position[2] - BATTERY_CENTER_Z - BATTERY_BAY_GUIDE_HEIGHT) * 1000.0:.2f} mm; "
                    f"release-bias target={np.round(pre_release_target, 5)}"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction_norm = float(np.linalg.norm(battery_error))
            if correction_norm > BATTERY_CLOSED_LOOP_MAX_STEP:
                battery_error *= BATTERY_CLOSED_LOOP_MAX_STEP / correction_norm
            correction_target = flange_position.copy()
            if lateral_force > 1.0:
                # Force is reported on the battery and already points away
                # from the contacting wall: follow it to unload contact.
                correction_target[:2] += 0.0005 * guide_force_xy / lateral_force
                if self.steps_in_state % 30 == 0:
                    print(
                        f"  side contact {lateral_force:.2f} N; geometric XY correction suspended, unloading"
                    )
            else:
                correction_target[:2] += battery_error
            correction_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=0.0001,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("Numerical IK repeatedly failed during battery closed-loop correction")
                return
            self.ik_failures = 0
            current_joints = self.robot.get_joint_positions()
            action.joint_positions = current_joints + np.clip(
                action.joint_positions - current_joints, -0.006, 0.006
            )
            self.controller.apply_action(action)
            return

        if self.state == "pre_entry_align_new":
            # Move the carried new battery to a fixed hover just above the guide
            # mouth, then close the loop on battery XY and attitude before any
            # part of the battery enters the close-fit bay.  This prevents the
            # visually/physically invalid behavior of inserting first and then
            # correcting pose inside the box.
            battery_position, battery_orientation = self.new_battery.get_world_pose()
            target_battery_center = BATTERY_BAY_POSITION.copy()
            target_battery_center[2] = (
                BATTERY_CENTER_Z
                + BATTERY_BAY_GUIDE_HEIGHT
                + ENTRY_HOVER_BOTTOM_CLEARANCE
            )
            battery_error = target_battery_center - battery_position
            battery_xy_error = float(np.linalg.norm(battery_error[:2]))
            battery_z_error = float(battery_error[2])
            upright_delta, battery_angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            battery_bottom = battery_position[2] - BATTERY_CENTER_Z
            bottom_clearance = battery_bottom - BATTERY_BAY_GUIDE_HEIGHT
            force_matrix = np.asarray(
                self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
            if lateral_force > 1.0:
                self._fail(
                    "New battery touched guide wall before entry alignment completed: "
                    f"{lateral_force:.2f} N"
                )
                return
            if battery_bottom <= BATTERY_BAY_GUIDE_HEIGHT:
                self._fail(
                    "New battery entered the guide before pre-entry alignment completed"
                )
                return
            self.stable_steps = (
                self.stable_steps + 1
                if battery_xy_error <= 0.0005
                and abs(battery_z_error) <= 0.0005
                and battery_angle_error <= BATTERY_YAW_TOLERANCE
                else 0
            )
            if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
                clearance, clearance_x, clearance_y = battery_bay_clearance_xy(
                    battery_position, battery_orientation
                )
                print(
                    "  pre-entry hover alignment: "
                    f"xy={battery_xy_error * 1000.0:.2f} mm, "
                    f"z_err={battery_z_error * 1000.0:.2f} mm, "
                    f"bottom_clearance={bottom_clearance * 1000.0:.2f} mm, "
                    f"clearance={clearance * 1000.0:.2f} mm "
                    f"(x={clearance_x * 1000.0:.2f}, y={clearance_y * 1000.0:.2f}), "
                    f"angle={np.rad2deg(battery_angle_error):.2f} deg"
                )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    "  pre-entry alignment locked above guide: "
                    f"xy={battery_xy_error * 1000.0:.2f} mm, "
                    f"bottom_clearance={bottom_clearance * 1000.0:.2f} mm, "
                    f"3D angle={np.rad2deg(battery_angle_error):.2f} deg"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction = battery_error.copy()
            xy_norm = float(np.linalg.norm(correction[:2]))
            if xy_norm > 0.0010:
                correction[:2] *= 0.0010 / xy_norm
            correction[2] = float(np.clip(correction[2], -0.00035, 0.00035))
            correction_target = flange_position + correction
            correction_orientation = quaternion_multiply(upright_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during pre-entry alignment")
                return
            self.ik_failures = 0
            current_joints = self.robot.get_joint_positions()
            action.joint_positions = current_joints + np.clip(
                action.joint_positions - current_joints, -0.004, 0.004
            )
            self.controller.apply_action(action)
            return

        if self.state == "force_insert_new":
            force_matrix = np.asarray(
                self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            raw_axial_force = float(abs(force_matrix[0, 2]))
            guide_force_xy = force_matrix[3:, :2].sum(axis=0)
            lateral_force = float(np.linalg.norm(guide_force_xy))
            self.max_axial_bay_force = max(self.max_axial_bay_force, raw_axial_force)
            self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
            self.filtered_axial_force += AXIAL_FORCE_FILTER_ALPHA * (
                raw_axial_force - self.filtered_axial_force
            )

            self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
            if self.lateral_contact_steps >= 3:
                self._fail(f"Unsafe sustained side contact during force insertion: {lateral_force:.2f} N")
                return
            if raw_axial_force > AXIAL_FORCE_MAX_SAFE:
                self._fail(f"Unsafe axial insertion force: {raw_axial_force:.2f} N")
                return

            battery_position, battery_orientation = self.new_battery.get_world_pose()
            battery_bottom = battery_position[2] - BATTERY_CENTER_Z
            clearance, clearance_x, clearance_y = battery_bay_clearance_xy(
                battery_position, battery_orientation
            )
            contact_breakdown = self._contact_breakdown(
                force_matrix, battery_position, battery_orientation
            )
            pad_pressure = self.gripper.estimate_pad_pressure(
                contact_breakdown["estimated_tool_pad_force_norm_n"]
            )
            self.max_estimated_pad_pressure = max(self.max_estimated_pad_pressure, pad_pressure)
            if battery_bottom <= BATTERY_BAY_GUIDE_HEIGHT + 0.001:
                self.min_new_insertion_clearance = min(self.min_new_insertion_clearance, clearance)
                if clearance < 0.0008 and lateral_force > 0.2:
                    self._fail(
                        "New battery side clearance collapsed during insertion: "
                        f"{clearance * 1000.0:.2f} mm, lateral={lateral_force:.2f} N"
                    )
                    return
            in_force_band = (
                abs(self.filtered_axial_force - AXIAL_FORCE_TARGET) <= AXIAL_FORCE_TOLERANCE
                and self.max_axial_bay_force > 0.5
                and battery_position[2] <= BATTERY_BAY_POSITION[2] + 0.0020
                and lateral_force <= 1.0
            )
            stable_steps_before_update = self.stable_steps
            self.stable_steps = self.stable_steps + 1 if in_force_band else 0
            if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
                print(
                    f"  hybrid insertion: Fz raw={raw_axial_force:.2f} N, "
                    f"filtered={self.filtered_axial_force:.2f} N, "
                    f"lateral={lateral_force:.2f} N, z={battery_position[2]:.5f} m, "
                    f"xy={np.round(battery_position[:2], 5)}, "
                    f"clearance={clearance * 1000.0:.2f} mm "
                    f"(x={clearance_x * 1000.0:.2f}, y={clearance_y * 1000.0:.2f}), "
                    f"yaw={np.rad2deg(quaternion_yaw(battery_orientation)):.2f} deg"
                )
            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction_target = flange_position.copy()
            force_error = AXIAL_FORCE_TARGET - self.filtered_axial_force
            contact_phase = (
                raw_axial_force > 0.5
                or battery_bottom <= BATTERY_BAY_GUIDE_HEIGHT + 0.006
                or battery_position[2] <= BATTERY_BAY_POSITION[2] + 0.003
            )
            if raw_axial_force > AXIAL_FIRST_CONTACT_THRESHOLD and not self.axial_first_contact_seen:
                self.axial_first_contact_seen = True
                self.axial_first_contact_steps = 0
            if self.axial_first_contact_seen:
                self.axial_first_contact_steps += 1
            self._append_contact_breakdown_trace(
                contact_breakdown=contact_breakdown,
                battery_position=battery_position,
                battery_orientation=battery_orientation,
                battery_bottom=battery_bottom,
                clearance=clearance,
                clearance_x=clearance_x,
                clearance_y=clearance_y,
                raw_axial_force=raw_axial_force,
                lateral_force=lateral_force,
            )
            if self.stable_steps >= AXIAL_FORCE_STABLE_STEPS:
                self._append_axial_trace(
                    raw_axial_force=raw_axial_force,
                    lateral_force=lateral_force,
                    battery_position=battery_position,
                    battery_orientation=battery_orientation,
                    battery_bottom=battery_bottom,
                    clearance=clearance,
                    clearance_x=clearance_x,
                    clearance_y=clearance_y,
                    target_flange_z=correction_target[2],
                    force_error=force_error,
                    contact_phase=contact_phase,
                    in_force_band=in_force_band,
                    stable_steps_before_update=stable_steps_before_update,
                )
                print(
                    f"  axial force stabilized at {self.filtered_axial_force:.2f} N "
                    f"for {AXIAL_FORCE_STABLE_STEPS} steps"
                )
                self._advance()
                return

            upright_delta, _ = limited_upright_correction(
                battery_orientation, 0.35 * BATTERY_YAW_MAX_STEP
            )
            correction_orientation = quaternion_multiply(upright_delta, flange_orientation)
            if lateral_force > 1.0:
                # Hybrid selection: suspend axial insertion and unload in the
                # measured lateral-force direction instead of chasing XY pose.
                correction_target[:2] += 0.0001 * guide_force_xy / lateral_force
                correction_target[2] += 0.00005
            else:
                # Hybrid selection matrix used in this simplified controller:
                # XY and yaw remain position-controlled while Z is governed by
                # the force/admittance loop.  This models the desired real
                # insertion behavior better than letting the battery drift until
                # it contacts a guide wall.
                battery_error = (
                    BATTERY_BAY_POSITION[:2] + INSERTION_ENTRY_BIAS - battery_position[:2]
                )
                error_norm = float(np.linalg.norm(battery_error))
                xy_step = 0.00080 if battery_bottom > BATTERY_BAY_GUIDE_HEIGHT else 0.00025
                if error_norm > xy_step:
                    battery_error *= xy_step / error_norm
                correction_target[:2] += battery_error
                in_first_contact_transition = (
                    self.axial_first_contact_seen
                    and self.axial_first_contact_steps <= AXIAL_FIRST_CONTACT_TRANSITION_STEPS
                )
                if in_first_contact_transition:
                    if raw_axial_force > AXIAL_FIRST_CONTACT_UNLOAD_THRESHOLD:
                        correction_target[2] += AXIAL_FIRST_CONTACT_UP_STEP
                    # Otherwise hold Z during the short first-contact transition.
                else:
                    correction_target[2] += self._axial_admittance_step(force_error, contact_phase)
            self._append_axial_trace(
                raw_axial_force=raw_axial_force,
                lateral_force=lateral_force,
                battery_position=battery_position,
                battery_orientation=battery_orientation,
                battery_bottom=battery_bottom,
                clearance=clearance,
                clearance_x=clearance_x,
                clearance_y=clearance_y,
                target_flange_z=correction_target[2],
                force_error=force_error,
                contact_phase=contact_phase,
                in_force_band=in_force_band,
                stable_steps_before_update=stable_steps_before_update,
            )
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during hybrid force insertion")
                return
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(action.joint_positions - current, -0.0015, 0.0015)
            self.controller.apply_action(action)
            return

        if self.state not in self.MOTION_STATES:
            self._fail(f"Unknown controller state: {self.state}")
            return

        target = self.targets[self.state]
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=TOOL_DOWN_ORIENTATION,
            position_tolerance=POSITION_TOLERANCE / 2.0,
            orientation_tolerance=0.05,
        )
        if not success:
            self.ik_failures += 1
            if self.ik_failures > 120:
                self._fail(f"Numerical IK repeatedly failed in state '{self.state}'")
            return

        if action.joint_positions is None or not np.all(np.isfinite(action.joint_positions)):
            self._fail(f"Numerical IK returned a non-finite action in state '{self.state}'")
            return

        self.ik_failures = 0
        current_joints = self.robot.get_joint_positions()
        action.joint_positions = current_joints + np.clip(
            action.joint_positions - current_joints, -0.012, 0.012
        )
        self.controller.apply_action(action)

        current_position, _ = self.ik.compute_end_effector_pose(position_only=True)
        error = float(np.linalg.norm(current_position - target))
        self.stable_steps = self.stable_steps + 1 if error <= POSITION_TOLERANCE else 0
        if self.stable_steps >= REQUIRED_STABLE_STEPS:
            print(f"  reached target; position error={error * 1000.0:.2f} mm")
            if self.state == "approach_old":
                self.gripper.max_mount_error = 0.0
                self.gripper.max_base_mount_error = 0.0
            if self.state in {"lift_old", "lift_new"}:
                battery_position, _ = self._active_battery().get_world_pose()
                if battery_position[2] < 0.10:
                    self._fail(
                        "Physical grasp failed: battery did not rise above 100 mm "
                        f"(z={battery_position[2]:.4f} m)"
                    )
                    return
                print(f"  physical grasp verified; battery z={battery_position[2]:.3f} m")
            self._advance()


def build_world() -> tuple[
    World,
    Robot,
    PhysicalRobotiq2F85Gripper,
    DynamicCuboid,
    DynamicCuboid,
    RigidContactView,
    RigidContactView,
    RigidContactView,
]:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")
    old_initial_position = BATTERY_BAY_POSITION + xy_perturbation_mm(ARGS.old_battery_xy_mm)
    new_initial_position = NEW_BATTERY_POSITION + xy_perturbation_mm(ARGS.new_battery_xy_mm)
    old_initial_orientation = yaw_orientation(ARGS.old_battery_yaw_deg)
    new_initial_orientation = yaw_orientation(ARGS.new_battery_yaw_deg)

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    add_demo_lighting()
    add_battery_bay_guides(world)
    set_battery_bay_collisions(True)
    high_friction_material = PhysicsMaterial(
        prim_path="/World/HighFrictionMaterial",
        name="high_friction_material",
        static_friction=2.0 * ARGS.friction_scale,
        dynamic_friction=1.5 * ARGS.friction_scale,
        restitution=0.0,
    )

    robot_asset = assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd"
    add_reference_to_stage(robot_asset, ROBOT_PRIM_PATH)
    # The imported Robotiq 2F-85 USD is used as the visual shell.  The two
    # simple dynamic fingertip pads below remain the collision/force-control
    # proxy because the exact battery and replaceable fingertip geometry are
    # still not fixed.
    robot = world.scene.add(Robot(prim_path=ROBOT_PRIM_PATH, name=ROBOT_NAME))
    robot.set_joints_default_state(
        positions=np.array([0.0, -0.5, 0.0002, 0.5, 0.0, 0.0, 0.0])
    )

    old_battery = world.scene.add(
        DynamicCuboid(
            prim_path="/World/OldBattery",
            name="old_battery",
            position=old_initial_position,
            orientation=old_initial_orientation,
            size=1.0,
            scale=BATTERY_SIZE,
            color=np.array([0.1, 0.35, 0.95]),
            mass=ARGS.battery_mass,
            physics_material=high_friction_material,
        )
    )
    new_battery = world.scene.add(
        DynamicCuboid(
            prim_path="/World/NewBattery",
            name="new_battery",
            position=new_initial_position,
            orientation=new_initial_orientation,
            size=1.0,
            scale=BATTERY_SIZE,
            color=np.array([0.95, 0.45, 0.08]),
            mass=ARGS.battery_mass,
            physics_material=high_friction_material,
        )
    )
    bay_contact_view = RigidContactView(
        prim_paths_expr="/World/NewBattery",
        filter_paths_expr=[
            BAY_BASE_PATH,
            LEFT_FINGER_PATH,
            RIGHT_FINGER_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="battery_bay_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=64,
    )
    old_bay_contact_view = RigidContactView(
        prim_paths_expr="/World/OldBattery",
        filter_paths_expr=[
            BAY_BASE_PATH,
            LEFT_FINGER_PATH,
            RIGHT_FINGER_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="old_battery_bay_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=64,
    )
    gripper_bay_contact_view = RigidContactView(
        prim_paths_expr="/World/PhysicalGripper/*Finger",
        filter_paths_expr=[
            BAY_BASE_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="gripper_bay_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=128,
    )
    VisualCuboid(
        prim_path="/World/RecycleMarker",
        name="recycle_marker",
        position=np.array([RECYCLE_POSITION[0], RECYCLE_POSITION[1], 0.002]),
        size=1.0,
        scale=np.array([0.14, 0.09, 0.004]),
        color=np.array([0.1, 0.8, 0.2]),
    )
    for side, x_offset in (("Left", -0.060), ("Right", 0.060)):
        VisualCuboid(
            prim_path=f"/World/BatteryBay/{side}Guide",
            name=f"battery_bay_{side.lower()}_guide",
            position=BATTERY_BAY_POSITION + np.array([x_offset, 0.0, 0.005]),
            size=1.0,
            scale=np.array([0.010, 0.085, 0.030]),
            color=np.array([0.35, 0.35, 0.38]),
        )

    flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
    flange_rotation = quats_to_rot_matrices(flange_orientation)
    palm_position = flange_position + flange_rotation @ np.array([0.0, 0.0, GRIPPER_PALM_LOCAL_Z])
    tool_center = flange_position + flange_rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
    open_center_offset = GRIPPER_OPEN_APERTURE / 2.0 + FINGER_THICKNESS / 2.0
    lateral = flange_rotation @ np.array([0.0, open_center_offset, 0.0])

    left_finger = world.scene.add(
        DynamicCuboid(
            prim_path=LEFT_FINGER_PATH,
            name="physical_left_finger",
            position=tool_center + lateral,
            orientation=flange_orientation,
            size=1.0,
            scale=np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]),
            color=np.array([0.05, 0.16, 0.34]),
            mass=0.20,
            physics_material=high_friction_material,
        )
    )
    right_finger = world.scene.add(
        DynamicCuboid(
            prim_path=RIGHT_FINGER_PATH,
            name="physical_right_finger",
            position=tool_center - lateral,
            orientation=flange_orientation,
            size=1.0,
            scale=np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]),
            color=np.array([0.05, 0.16, 0.34]),
            mass=0.20,
            physics_material=high_friction_material,
        )
    )
    stem = add_visual_cylinder(
        prim_path=GRIPPER_STEM_PATH,
        local_translation=np.array([0.0, 0.0, GRIPPER_STEM_LOCAL_Z]),
        radius=0.026,
        height=0.116,
        color=np.array([0.16, 0.16, 0.18]),
    )
    add_visual_cylinder(
        prim_path=GRIPPER_MOUNT_PLATE_PATH,
        local_translation=np.array([0.0, 0.0, GRIPPER_MOUNT_LOCAL_Z]),
        radius=0.044,
        height=0.028,
        color=np.array([0.08, 0.08, 0.10]),
    )
    add_robotiq_visual_model()
    stage = get_current_stage()
    palm_body_prim = UsdGeom.Xform.Define(stage, GRIPPER_PALM_BODY_PATH).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(palm_body_prim)
    UsdPhysics.MassAPI.Apply(palm_body_prim).CreateMassAttr(0.50)
    palm_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(palm_body_prim)
    palm_physx.CreateSolverPositionIterationCountAttr(128)
    palm_physx.CreateSolverVelocityIterationCountAttr(16)
    PhysxSchema.PhysxContactReportAPI.Apply(palm_body_prim).CreateThresholdAttr(0.0)
    palm = SingleXFormPrim(GRIPPER_PALM_BODY_PATH)
    palm.set_world_pose(palm_position, flange_orientation)
    fixed_joint = UsdPhysics.FixedJoint.Define(stage, GRIPPER_FIXED_JOINT_PATH)
    fixed_joint.GetBody0Rel().SetTargets([Sdf.Path(END_EFFECTOR_PRIM_PATH)])
    fixed_joint.GetBody1Rel().SetTargets([Sdf.Path(GRIPPER_PALM_BODY_PATH)])
    fixed_joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, GRIPPER_PALM_LOCAL_Z))
    fixed_joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    fixed_joint.GetExcludeFromArticulationAttr().Set(True)

    drives = []
    for path, finger_path, lower, upper, target in (
        (LEFT_SLIDE_PATH, LEFT_FINGER_PATH, 0.021, 0.051, open_center_offset),
        (RIGHT_SLIDE_PATH, RIGHT_FINGER_PATH, -0.051, -0.021, -open_center_offset),
    ):
        joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        joint.GetBody0Rel().SetTargets([Sdf.Path(GRIPPER_PALM_BODY_PATH)])
        joint.GetBody1Rel().SetTargets([Sdf.Path(finger_path)])
        joint.GetAxisAttr().Set(UsdPhysics.Tokens.y)
        joint.GetLowerLimitAttr().Set(lower)
        joint.GetUpperLimitAttr().Set(upper)
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, GRIPPER_SLIDE_LOCAL_Z))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.GetExcludeFromArticulationAttr().Set(True)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.GetTypeAttr().Set("force")
        drive.GetStiffnessAttr().Set(5000.0)
        drive.GetDampingAttr().Set(200.0)
        drive.GetMaxForceAttr().Set(200.0)
        drive.GetTargetPositionAttr().Set(target)
        drives.append(drive)
    gripper = PhysicalRobotiq2F85Gripper(left_finger, right_finger, stem, palm, drives[0], drives[1])
    set_prim_visible(LEFT_FINGER_PATH, False)
    set_prim_visible(RIGHT_FINGER_PATH, False)
    print(
        "Robotiq 2F-85 proxy configured: "
        f"max_width={ROBOTIQ_2F85_MAX_WIDTH * 1000.0:.1f} mm, "
        f"task_closed_width={GRIPPER_CLOSED_APERTURE * 1000.0:.1f} mm, "
        f"pad_size={np.round(np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]) * 1000.0, 1)} mm, "
        "visual_usd=ROS-Industrial 2F-85 synchronized to aperture, physics=hidden dual prismatic fingertip pads"
    )
    for battery_path in ("/World/OldBattery", "/World/NewBattery"):
        battery_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(get_current_stage().GetPrimAtPath(battery_path))
        battery_physx.CreateAngularDampingAttr(10.0)
        battery_physx.CreateLinearDampingAttr(0.5)
        battery_physx.CreateSolverPositionIterationCountAttr(128)
        battery_physx.CreateSolverVelocityIterationCountAttr(16)
    for finger_path in (LEFT_FINGER_PATH, RIGHT_FINGER_PATH):
        finger_prim = get_current_stage().GetPrimAtPath(finger_path)
        finger_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(finger_prim)
        finger_physx.CreateSolverPositionIterationCountAttr(128)
        finger_physx.CreateSolverVelocityIterationCountAttr(16)
        PhysxSchema.PhysxContactReportAPI.Apply(finger_prim).CreateThresholdAttr(0.0)
    world.reset()
    bay_contact_view.initialize()
    old_bay_contact_view.initialize()
    gripper_bay_contact_view.initialize()
    gripper.set_collisions_enabled(False)
    if not ARGS.headless:
        set_camera_view(
            eye=np.array([1.05, 0.80, 0.58]),
            target=np.array([0.48, 0.00, 0.16]),
            camera_prim_path="/OmniverseKit_Persp",
        )
    return (
        world,
        robot,
        gripper,
        old_battery,
        new_battery,
        old_bay_contact_view,
        bay_contact_view,
        gripper_bay_contact_view,
    )


def main() -> int:
    try:
        print_regression_configuration()
        (
            world,
            robot,
            gripper,
            old_battery,
            new_battery,
            old_bay_contact_view,
            bay_contact_view,
            gripper_bay_contact_view,
        ) = build_world()
        controller = BatterySwapController(
            robot,
            gripper,
            old_battery,
            new_battery,
            old_bay_contact_view,
            bay_contact_view,
            gripper_bay_contact_view,
        )

        for _ in range(ARGS.max_steps):
            if not simulation_app.is_running():
                break
            gripper.sync_to_flange()
            world.step(render=not ARGS.headless)
            if ARGS.step_delay > 0.0:
                time.sleep(ARGS.step_delay)
            if world.is_playing():
                controller.step()
            if controller.done or controller.failed:
                # Let both released batteries settle before measuring results.
                for _ in range(120):
                    gripper.sync_to_flange()
                    world.step(render=not ARGS.headless)
                break

        if ARGS.trace_axial_force is not None:
            controller.write_axial_trace(ARGS.trace_axial_force)
            print(f"Axial force trace CSV: {ARGS.trace_axial_force}")
        if ARGS.trace_contact_breakdown is not None:
            controller.write_contact_breakdown_trace(ARGS.trace_contact_breakdown)
            print(f"Contact breakdown trace CSV: {ARGS.trace_contact_breakdown}")

        if controller.failed:
            print(f"RESULT: FAILED - {controller.failure_reason}")
            return 1
        if not controller.done:
            print(f"RESULT: FAILED - global step limit ({ARGS.max_steps}) reached")
            return 1

        old_final_position, old_final_orientation = old_battery.get_world_pose()
        new_final_position, new_final_orientation = new_battery.get_world_pose()
        _, old_final_angle = limited_upright_correction(old_final_orientation, np.pi)
        _, new_final_angle = limited_upright_correction(new_final_orientation, np.pi)
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        rotation = quats_to_rot_matrices(flange_orientation)
        expected_tool_center = flange_position + rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
        left_position, _ = gripper.left_finger.get_world_pose()
        right_position, _ = gripper.right_finger.get_world_pose()
        mount_error = float(np.linalg.norm((left_position + right_position) / 2.0 - expected_tool_center))
        old_xy_error = float(np.linalg.norm(old_final_position[:2] - RECYCLE_POSITION[:2]))
        old_z_error = abs(float(old_final_position[2] - RECYCLE_POSITION[2]))
        new_xy_error = float(np.linalg.norm(new_final_position[:2] - BATTERY_BAY_POSITION[:2]))
        new_z_error = abs(float(new_final_position[2] - BATTERY_BAY_POSITION[2]))
        gripper_status = gripper.interface_status()
        gripper_mount = gripper.mounting_summary()
        battery_model = battery_model_summary()
        new_seating = controller.battery_seating_status(new_final_position, new_final_orientation)
        print(f"Final old battery position: {np.round(old_final_position, 5)}")
        print(f"Final new battery position: {np.round(new_final_position, 5)}")
        print(
            f"Final battery 3D angle error: old={np.rad2deg(old_final_angle):.2f} deg, "
            f"new={np.rad2deg(new_final_angle):.2f} deg"
        )
        print(f"Final finger-center error: {mount_error * 1000.0:.2f} mm")
        print(f"Maximum finger-center deflection: {gripper.max_mount_error * 1000.0:.2f} mm")
        print(f"Maximum palm-to-flange mount error: {gripper.max_base_mount_error * 1000.0:.2f} mm")
        print(
            "Robotiq 2F-85 proxy interface: "
            f"backend={gripper_status['backend']}, "
            f"command={gripper_status['command']}, "
            f"target_width={float(gripper_status['target_width_m']) * 1000.0:.1f} mm, "
            f"actual_width={float(gripper_status['actual_width_m']) * 1000.0:.1f} mm, "
            f"speed={float(gripper_status['speed_m_s']) * 1000.0:.1f} mm/s, "
            f"force={float(gripper_status['force_n']):.1f} N, "
            f"commands={int(gripper_status['command_count'])}"
        )
        print(
            "Robotiq 2F-85 proxy dynamics/contact: "
            f"max_width_step={float(gripper_status['max_width_step_m']) * 1000.0:.2f} mm/step, "
            f"max_pad_pressure={float(gripper_status['max_pad_pressure_pa']) / 1000.0:.2f} kPa, "
            f"max_grasp_slip={controller.max_grasp_slip * 1000.0:.2f} mm "
            f"(old={controller.max_old_grasp_slip * 1000.0:.2f}, "
            f"new={controller.max_new_grasp_slip * 1000.0:.2f})"
        )
        print(
            "Mount/TCP model: "
            f"flange_to_tcp_z={gripper_mount['flange_to_tcp_z_m'] * 1000.0:.1f} mm, "
            f"palm_z={gripper_mount['palm_local_z_m'] * 1000.0:.1f} mm, "
            f"pad_area={gripper_mount['pad_contact_area_m2'] * 1e6:.1f} mm^2, "
            f"nominal_mu={gripper_mount['nominal_pad_mu']:.2f}"
        )
        print(
            "Battery/bay model: "
            f"size={battery_model['battery_length_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_width_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_height_m'] * 1000.0:.1f} mm, "
            f"mass={battery_model['battery_mass_kg']:.2f} kg, "
            f"bay_clearance={battery_model['bay_clearance_m'] * 1000.0:.1f} mm, "
            f"guide_height={battery_model['bay_guide_height_m'] * 1000.0:.1f} mm, "
            f"seat_tol_xy/z={battery_model['seat_xy_tolerance_m'] * 1000.0:.1f}/"
            f"{battery_model['seat_z_tolerance_m'] * 1000.0:.1f} mm, "
            f"seat_yaw_tol={np.rad2deg(battery_model['seat_yaw_tolerance_rad']):.2f} deg, "
            f"slip_limit={battery_model['grasp_slip_limit_m'] * 1000.0:.1f} mm"
        )
        print(
            "New battery seating status: "
            f"seated={bool(new_seating['seated'])}, "
            f"xy={float(new_seating['xy_error_m']) * 1000.0:.2f} mm, "
            f"z={float(new_seating['z_error_m']) * 1000.0:.2f} mm, "
            f"yaw={np.rad2deg(float(new_seating['yaw_error_rad'])):.2f} deg, "
            f"bottom={float(new_seating['bottom_height_m']) * 1000.0:.2f} mm"
        )
        print(
            "Axial admittance control: "
            f"mass={AXIAL_ADMITTANCE_MASS:.2f} kg, "
            f"damping={AXIAL_ADMITTANCE_DAMPING:.1f} N*s/m, "
            f"stiffness={AXIAL_ADMITTANCE_STIFFNESS:.1f} N/m, "
            f"max_velocity={controller.max_axial_admittance_velocity * 1000.0:.2f} mm/s, "
            f"max_step={controller.max_axial_admittance_step * 1000.0:.3f} mm, "
            f"max_force_error={controller.max_axial_force_error:.2f} N, "
            f"energy={controller.axial_admittance_energy:.6f} J"
        )
        print(f"Old battery recycle error: xy={old_xy_error * 1000.0:.2f} mm, z={old_z_error * 1000.0:.2f} mm")
        print(f"New battery insertion error: xy={new_xy_error * 1000.0:.2f} mm, z={new_z_error * 1000.0:.2f} mm")
        print(f"Maximum lateral battery-bay contact force: {controller.max_lateral_bay_force:.2f} N")
        print(
            "Maximum old-battery extraction lateral force: "
            f"{controller.max_old_extraction_lateral_force:.2f} N"
        )
        print(f"Maximum gripper-bay contact force: {controller.max_gripper_bay_force:.2f} N")
        print(
            "Maximum equivalent environment force estimate: "
            f"{controller.max_equivalent_environment_force:.2f} N"
        )
        print(
            "Maximum equivalent environment torque estimate: "
            f"{controller.max_equivalent_environment_torque:.4f} N*m"
        )
        print(
            "Maximum estimated tool-pad reaction force: "
            f"{controller.max_estimated_tool_pad_force:.2f} N"
        )
        print(
            "Maximum estimated tool-pad reaction torque: "
            f"{controller.max_estimated_tool_pad_torque:.4f} N*m"
        )
        guide_lateral_summary = ", ".join(
            f"{label}={controller.max_component_lateral_force[label]:.2f}N"
            for label in BAY_CONTACT_LABELS
        )
        print(f"Maximum per-guide lateral forces: {guide_lateral_summary}")
        print(
            "Minimum old-battery extraction side clearance: "
            f"{controller.min_old_extraction_clearance * 1000.0:.2f} mm"
        )
        print(
            "Minimum new-battery insertion side clearance: "
            f"{controller.min_new_insertion_clearance * 1000.0:.2f} mm"
        )
        print(f"Maximum axial battery-bay contact force: {controller.max_axial_bay_force:.2f} N")
        print(
            "RESULT_METRICS "
            f"old_xy_error_mm={old_xy_error * 1000.0:.2f} "
            f"old_z_error_mm={old_z_error * 1000.0:.2f} "
            f"new_xy_error_mm={new_xy_error * 1000.0:.2f} "
            f"new_z_error_mm={new_z_error * 1000.0:.2f} "
            f"old_angle_deg={np.rad2deg(old_final_angle):.2f} "
            f"new_angle_deg={np.rad2deg(new_final_angle):.2f} "
            f"max_lateral_force_n={controller.max_lateral_bay_force:.2f} "
            f"max_old_extraction_lateral_force_n={controller.max_old_extraction_lateral_force:.2f} "
            f"max_gripper_bay_force_n={controller.max_gripper_bay_force:.2f} "
            f"max_equivalent_environment_force_n={controller.max_equivalent_environment_force:.2f} "
            f"max_equivalent_environment_torque_nm={controller.max_equivalent_environment_torque:.4f} "
            f"max_estimated_tool_pad_force_n={controller.max_estimated_tool_pad_force:.2f} "
            f"max_estimated_tool_pad_torque_nm={controller.max_estimated_tool_pad_torque:.4f} "
            f"gripper_target_width_mm={float(gripper_status['target_width_m']) * 1000.0:.1f} "
            f"gripper_actual_width_mm={float(gripper_status['actual_width_m']) * 1000.0:.1f} "
            f"gripper_commanded_force_n={float(gripper_status['force_n']):.1f} "
            f"gripper_command_count={int(gripper_status['command_count'])} "
            f"gripper_max_width_step_mm={float(gripper_status['max_width_step_m']) * 1000.0:.2f} "
            f"max_pad_pressure_kpa={float(gripper_status['max_pad_pressure_pa']) / 1000.0:.2f} "
            f"max_grasp_slip_mm={controller.max_grasp_slip * 1000.0:.2f} "
            f"flange_to_tcp_z_mm={gripper_mount['flange_to_tcp_z_m'] * 1000.0:.1f} "
            f"battery_length_mm={battery_model['battery_length_m'] * 1000.0:.1f} "
            f"battery_width_mm={battery_model['battery_width_m'] * 1000.0:.1f} "
            f"battery_height_mm={battery_model['battery_height_m'] * 1000.0:.1f} "
            f"battery_mass_kg={battery_model['battery_mass_kg']:.2f} "
            f"bay_clearance_mm={battery_model['bay_clearance_m'] * 1000.0:.1f} "
            f"bay_guide_height_mm={battery_model['bay_guide_height_m'] * 1000.0:.1f} "
            f"seat_xy_tolerance_mm={battery_model['seat_xy_tolerance_m'] * 1000.0:.1f} "
            f"seat_z_tolerance_mm={battery_model['seat_z_tolerance_m'] * 1000.0:.1f} "
            f"seat_yaw_tolerance_deg={np.rad2deg(battery_model['seat_yaw_tolerance_rad']):.2f} "
            f"grasp_slip_limit_mm={battery_model['grasp_slip_limit_m'] * 1000.0:.1f} "
            f"new_battery_seated={int(bool(new_seating['seated']))} "
            f"admittance_mass_kg={AXIAL_ADMITTANCE_MASS:.2f} "
            f"admittance_damping_ns_m={AXIAL_ADMITTANCE_DAMPING:.1f} "
            f"admittance_max_velocity_mm_s={controller.max_axial_admittance_velocity * 1000.0:.2f} "
            f"admittance_max_step_mm={controller.max_axial_admittance_step * 1000.0:.3f} "
            f"admittance_energy_j={controller.axial_admittance_energy:.6f} "
            f"min_old_clearance_mm={controller.min_old_extraction_clearance * 1000.0:.2f} "
            f"min_new_clearance_mm={controller.min_new_insertion_clearance * 1000.0:.2f} "
            f"max_axial_force_n={controller.max_axial_bay_force:.2f}"
        )
        if mount_error > 0.005:
            print("RESULT: FAILED - final finger-center error exceeded 5 mm")
            return 1
        if gripper.max_base_mount_error > 0.002:
            print("RESULT: FAILED - palm-to-flange mount error exceeded 2 mm")
            return 1
        if gripper.max_mount_error > 0.015:
            print("RESULT: FAILED - moving gripper mount error exceeded 15 mm")
            return 1
        if controller.max_grasp_slip > GRASP_SLIP_MAX_SAFE:
            print("RESULT: FAILED - battery slip exceeded safe threshold")
            return 1
        if not bool(new_seating["seated"]):
            print("RESULT: FAILED - new battery seating detector did not confirm seated state")
            return 1
        if max(old_xy_error, old_z_error, new_xy_error, new_z_error) > 0.03:
            print("RESULT: FAILED - a battery is outside the 30 mm acceptance region")
            return 1
        if old_final_angle > np.deg2rad(2.0):
            print("RESULT: FAILED - old battery recycle orientation exceeded 2 deg")
            return 1
        if new_final_angle > np.deg2rad(2.0):
            print("RESULT: FAILED - new battery insertion orientation exceeded 2 deg")
            return 1
        if controller.max_gripper_bay_force > GRIPPER_BAY_CONTACT_MAX_SAFE:
            print("RESULT: FAILED - gripper contacted the battery bay")
            return 1
        if controller.max_lateral_bay_force > 1.0:
            print("RESULT: FAILED - insertion side force exceeded 1 N")
            return 1
        if controller.min_new_insertion_clearance < -0.0001:
            print("RESULT: FAILED - new battery geometrically penetrated side guide clearance")
            return 1

        print("RESULT: SUCCESS")
        if ARGS.keep_open and not ARGS.headless:
            print("Demo complete. Close the Isaac Sim window to exit.")
            while simulation_app.is_running():
                gripper.sync_to_flange()
                world.step(render=True)
                time.sleep(max(ARGS.step_delay, 1.0 / 60.0))
        return 0
    except Exception as exc:
        carb.log_error(f"Fatal error: {exc}")
        print(f"RESULT: FAILED - {exc}", file=sys.stderr)
        return 1
    finally:
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
