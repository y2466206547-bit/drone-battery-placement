#!/usr/bin/env python3
"""Stage-6 ANAFI Ai horizontal battery-swap integration candidate.

Parrot's official STEP assembly supplies both the empty ANAFI Ai body and the
factory ``ANA2_BATTERY_ASSY``.  The visible battery is the separated official
mesh; a smaller hidden cuboid carries mass, gravity, friction and stable contact
for Isaac Sim.  The installed pack is removed along world -X and inserted along
world +X.  Keeping this as a parameterized insertion axis lets a later vertical
UAV replace the assets, axis and measured parameters without discarding the
task-state, friction-grasp and contact-control interfaces.

This 20.4.8 file remains an integration experiment until full physics and GUI
review pass.  It does not validate a real product swap or flight balance.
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
        default=0.366,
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
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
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
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROBOT_PRIM_PATH = "/World/Rizon4"
ROBOT_NAME = "rizon4"
LULA_ROBOT_NAME = "Rizon4"
END_EFFECTOR_FRAME = "flange"
END_EFFECTOR_PRIM_PATH = f"{ROBOT_PRIM_PATH}/flange"
# Flexiv's official Rizon xacro defines ``flange`` as an empty fixed-frame link
# and provides inertia only through link7. Preserve Isaac's audited effective
# fallback explicitly so the imported asset is deterministic and warning-free
# without changing the contact dynamics used by the existing controller.
RIZON_FLANGE_EXPLICIT_MASS = 1.0
RIZON_FLANGE_EXPLICIT_INERTIA = 0.004
GRIPPER_MODEL_NAME = "ROBOTIQ 2F-85 Adaptive Gripper"
PHYSICAL_GRIPPER_ROOT_PATH = f"{END_EFFECTOR_PRIM_PATH}/ROBOTIQ2F85Adaptive"
PROJECT_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "assets").is_dir() and (parent / "steps").is_dir()
)
LOCAL_ROBOTIQ_2F85_USD_PATH = (
    PROJECT_ROOT
    / "assets"
    / "robotiq_2f85"
    / "usd"
    / "robotiq_arg2f_85_imported.usd"
)
LOCAL_ANAFI_BODY_VISUAL_USD_PATH = (
    PROJECT_ROOT
    / "assets"
    / "commercial_drones"
    / "parrot_anafi_ai"
    / "anafi_ai_body_empty_visual.usd"
)
LOCAL_ANAFI_BODY_COLLISION_USD_PATH = (
    LOCAL_ANAFI_BODY_VISUAL_USD_PATH.parent
    / "anafi_ai_body_empty_collision_bay_cutout.usd"
)
LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH = (
    LOCAL_ANAFI_BODY_VISUAL_USD_PATH.parent / "anafi_ai_battery_visual.usd"
)
ANAFI_VISUAL_ROOT_PATH = "/World/AnafiAiBodyVisual"
ANAFI_COLLISION_ROOT_PATH = "/World/AnafiAiBodyCollision"
ANAFI_BODY_LOCAL_MIN = np.array([-0.14477, -0.24893, -0.02120])
ANAFI_BODY_LOCAL_MAX = np.array([0.13035, 0.24891, 0.10052])
ANAFI_BATTERY_VISUAL_LOCAL_MIN = np.array([-0.1770226, -0.0291517, -0.0049070])
ANAFI_BATTERY_VISUAL_LOCAL_MAX = np.array([-0.0114000, 0.0291517, 0.0514000])
ANAFI_BATTERY_VISUAL_LOCAL_CENTER = 0.5 * (
    ANAFI_BATTERY_VISUAL_LOCAL_MIN + ANAFI_BATTERY_VISUAL_LOCAL_MAX
)
ANAFI_BATTERY_VISUAL_SIZE = (
    ANAFI_BATTERY_VISUAL_LOCAL_MAX - ANAFI_BATTERY_VISUAL_LOCAL_MIN
)
ANAFI_WORKCELL_MIN_STATIC_CLEARANCE = 0.050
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

# The visible shape is the factory battery.  The stable convex proxy uses the
# factory length and width so the complete fingertip sits on a continuous real
# grasp face; only height remains inset to avoid replacing the detailed shell
# with an unstable concave rigid collider.  The visible shell, collision
# surface and real fingertip contact plane therefore coincide at the grasp.
BATTERY_SIZE = np.array(
    [
        float(ANAFI_BATTERY_VISUAL_SIZE[0]),
        float(ANAFI_BATTERY_VISUAL_SIZE[1]),
        0.044,
    ]
)
BATTERY_MASS = 0.366
BATTERY_CENTER_Z = BATTERY_SIZE[2] / 2.0
# The pad centre is 163 mm behind the ANAFI asset origin.  At the seated pose
# this keeps the complete 20 mm pad on the factory battery's exposed rear zone
# and leaves about 5 mm to the hidden guide mouth (about 8 mm to the body lip).
BATTERY_GRASP_POINT_OFFSET = np.array([-0.0687887, 0.0, 0.0])
NEW_BATTERY_CENTER_GRASP_OFFSET = np.zeros(3)
BATTERY_GRASP_POINT_Z_OFFSET = 0.0
INSERTION_AXIS = np.array([1.0, 0.0, 0.0])
REMOVAL_AXIS = -INSERTION_AXIS
BATTERY_BAY_POSITION = np.array([0.500, -0.250, 0.320])
ANAFI_CARRIER_ROOT_POSITION = BATTERY_BAY_POSITION - ANAFI_BATTERY_VISUAL_LOCAL_CENTER
ANAFI_BODY_WORLD_MIN = ANAFI_CARRIER_ROOT_POSITION + ANAFI_BODY_LOCAL_MIN
ANAFI_BODY_WORLD_MAX = ANAFI_CARRIER_ROOT_POSITION + ANAFI_BODY_LOCAL_MAX
PRE_ENTRY_STANDOFF = 0.160
FULL_EXTRACTION_STROKE = 0.210
PRE_ENTRY_BATTERY_POSITION = BATTERY_BAY_POSITION - INSERTION_AXIS * PRE_ENTRY_STANDOFF
EXTRACTED_BATTERY_POSITION = BATTERY_BAY_POSITION - INSERTION_AXIS * FULL_EXTRACTION_STROKE

# The original guide/clip remains visible in the official body CAD.  These
# inset named proxies provide deterministic force decomposition and a compliant
# front stop without inventing a second visible battery box.
BAY_BASE_CONTACT_STIFFNESS = 20_000.0
BAY_BASE_CONTACT_DAMPING = 250.0
BATTERY_BAY_CLEARANCE = 0.002
# Use one physical seated-pose reference for both force-insertion control and
# final acceptance.  The compliant front stop is 2 mm beyond the nominal CAD
# centre, while the released pack rests 2 mm lower on the support guide.
BATTERY_BAY_SUPPORTED_SEAT_POSITION = (
    BATTERY_BAY_POSITION
    + INSERTION_AXIS * BATTERY_BAY_CLEARANCE
    - np.array([0.0, 0.0, BATTERY_BAY_CLEARANCE])
)
BATTERY_BAY_WALL_THICKNESS = 0.006
BATTERY_BAY_GUIDE_LENGTH = 0.132
BATTERY_BAY_GUIDE_CENTER_X = 0.5 * (
    ANAFI_BODY_WORLD_MIN[0] + BATTERY_BAY_POSITION[0] + BATTERY_SIZE[0] / 2.0
)
BATTERY_BAY_GUIDE_ENTRY_X = ANAFI_BODY_WORLD_MIN[0]
NEW_REGRASP_GUIDE_ENGAGEMENT = 0.040
NEW_REGRASP_BATTERY_POSITION = PRE_ENTRY_BATTERY_POSITION.copy()
NEW_REGRASP_BATTERY_POSITION[0] = (
    BATTERY_BAY_GUIDE_ENTRY_X - 0.5 * BATTERY_SIZE[0] + NEW_REGRASP_GUIDE_ENGAGEMENT
)
BATTERY_BAY_STOP_INNER_X = (
    BATTERY_BAY_POSITION[0] + BATTERY_SIZE[0] / 2.0 + BATTERY_BAY_CLEARANCE
)
BATTERY_BAY_GUIDE_HEIGHT = BATTERY_BAY_GUIDE_LENGTH
BATTERY_BAY_CHAMFER_HEIGHT = 0.010
BATTERY_BAY_CHAMFER_OUTSET = 0.008
BATTERY_BAY_RAIL_HEIGHT = 0.004
BATTERY_BAY_RAIL_WIDTH = 0.004
BATTERY_BAY_LATCH_HEIGHT = 0.006
BATTERY_BAY_LATCH_WIDTH = 0.004
SERVICE_PLATFORM_TOP_Z = 0.250
SERVICE_PLATFORM_SIZE = np.array([0.38, 0.58, SERVICE_PLATFORM_TOP_Z])
SERVICE_PLATFORM_POSITION = np.array([0.59, -0.25, SERVICE_PLATFORM_TOP_Z / 2.0])
LATCH_ACTUATOR_PATH = "/World/BatteryLatchActuator"
LATCH_ACTUATOR_RETRACTED = np.array([0.438, -0.250, 0.278])
LATCH_ACTUATOR_PRESSED = LATCH_ACTUATOR_RETRACTED + np.array([0.0, 0.0, 0.010])

RECYCLE_TRAY_TOP_Z = 0.055
RECYCLE_TRAY_SIZE = np.array([0.19, 0.13, RECYCLE_TRAY_TOP_Z])
RECYCLE_RELEASE_CLEARANCE = 0.0010
RECYCLE_RELEASE_MAX_LINEAR_SPEED = 0.001
RECYCLE_RELEASE_STABLE_STEPS = 30
RECYCLE_RELEASE_WINDOW_STEPS = 30
RECYCLE_SUPPORTED_XY_SETTLE_TOLERANCE = 0.005
RECYCLE_DESCENT_XY_MAX_STEP = 0.00030
RECYCLE_POSITION = np.array([0.30, 0.16, BATTERY_CENTER_Z + RECYCLE_TRAY_TOP_Z])
NEW_BATTERY_STAND_TOP_Z = 0.055
NEW_BATTERY_STAND_SIZE = np.array([0.19, 0.13, NEW_BATTERY_STAND_TOP_Z])
NEW_BATTERY_POSITION = np.array([0.55, 0.16, BATTERY_CENTER_Z + NEW_BATTERY_STAND_TOP_Z])
PRE_INSERTION_CLEARANCE = 0.140
PRE_INSERTION_MIN_BOTTOM_CLEARANCE = 0.020
BAY_TOP_SAFE_BOTTOM_CLEARANCE = 0.020
ENTRY_HOVER_BOTTOM_CLEARANCE = PRE_ENTRY_STANDOFF
OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE = 0.050
OLD_EXTRACTION_UP_STEP = 0.00035
BAY_GUIDE_TOP_Z = BATTERY_BAY_POSITION[2] + BATTERY_SIZE[2] / 2.0
BAY_CONTACT_PATHS = [
    "/World/BatteryBay/YMinusGuide",
    "/World/BatteryBay/YPlusGuide",
    "/World/BatteryBay/ZMinusGuide",
    "/World/BatteryBay/ZPlusGuide",
]
BAY_CONTACT_LABELS = [
    "y_minus_guide",
    "y_plus_guide",
    "z_minus_guide",
    "z_plus_guide",
]
CONTACT_COMPONENT_LABELS = [
    "base",
    "left_finger",
    "right_finger",
    *BAY_CONTACT_LABELS,
]
BAY_BASE_PATH = "/World/BatteryBay/InsertionStop"

# Distance from the Rizon flange to the ROBOTIQ 2F Adaptive proxy fingertip center.
FLANGE_TO_GRIP_POINT_OFFSET = 0.20
APPROACH_CLEARANCE = 0.12
POSITION_TOLERANCE = 0.008
REQUIRED_STABLE_STEPS = 12
STATE_TIMEOUT_STEPS = 900
STATE_TIMEOUT_BY_STATE = {
    "release_latch": 180,
    "extract_old": 3000,
    "lift_old": 1800,
    "transfer_old": 3000,
    "descend_recycle": 1800,
    "lift_new": 1800,
    "transfer_new": 5000,
    "partial_insert_new": 2400,
    "align_new_regrasp": 1800,
    "level_new_regrasp": 1800,
    "descend_bay": 1800,
    "force_insert_new": 22000,
}
# The lab gripper was measured at about 9 cm maximum opening, so the current
# model is treated as a Robotiq 2F-85.  The battery and fingertip geometry are
# still not final, so the collision pads remain parameterized.
GRIPPER_OPEN_APERTURE = 0.085
GRIPPER_FAST_APERTURE = 0.070
# The 2 mm closing overtravel represents 1 mm compression of a replaceable
# rubber pad on each side.  The measured collision pads stop at the battery
# surface; the imported Robotiq visual follows that measured position.
GRIPPER_CLOSED_APERTURE = float(ANAFI_BATTERY_VISUAL_SIZE[1] - 0.002)
FINGER_THICKNESS = 0.012
# The collision proxy represents the replaceable fingertip pads, not the full
# adaptive linkage.  Keeping this shorter than the 40 mm battery height lets the
# gripper hold the upper side faces while the battery bottom seats in the bay,
# which matches a realistic access-slot design and avoids impossible fingertip
# penetration into the battery box.
FINGER_LENGTH = 0.032
FINGER_WIDTH = 0.020
GRIPPER_PALM_LOCAL_Z = 0.165
# The palm Xform carries the fixed gripper mechanism while the two 0.20 kg
# moving pads are separate bodies. These values explicitly preserve PhysX's
# audited fallback for the existing 0.50 kg empty proxy.
GRIPPER_PALM_PROXY_MASS = 0.50
GRIPPER_PALM_PROXY_INERTIA = 0.002
GRIPPER_STEM_LOCAL_Z = 0.080
GRIPPER_MOUNT_LOCAL_Z = 0.022
GRIPPER_SLIDE_LOCAL_Z = 0.035
GRIPPER_COMMAND_STEPS = 90
GRIPPER_ALIGN_STEPS = 30
ROBOTIQ_2F85_MIN_WIDTH = 0.0
ROBOTIQ_2F85_MAX_WIDTH = 0.085
ROBOTIQ_2F85_DEFAULT_SPEED = 0.020
# The rear-edge grasp must resist the pitch moment of the long ANAFI pack, not
# merely mg translation.  The combined 0.40 kg / 0.9-friction regression
# measured 169.27 N total normal from a 200 N command but required 175.8 N;
# 220 N adds a small measured-transfer margin and remains below the physical
# 2F-85 command ceiling.  It must be revalidated against the real battery shell
# before hardware use.
ROBOTIQ_2F85_DEFAULT_FORCE = 220.0
ROBOTIQ_2F85_MAX_COMMAND_FORCE = 235.0
ROBOTIQ_INTERFACE_WIDTH_TOLERANCE = 0.001
ROBOTIQ_PAD_DESIGN_COMPRESSION = 0.001
ROBOTIQ_FORCE_TRANSMISSION_FACTOR = 0.75
ROBOTIQ_PAD_CONTACT_AREA = FINGER_WIDTH * FINGER_LENGTH
BATTERY_SHELL_STATIC_FRICTION = 0.50
BATTERY_SHELL_DYNAMIC_FRICTION = 0.40
ROBOTIQ_PAD_STATIC_FRICTION = 0.80
ROBOTIQ_PAD_DYNAMIC_FRICTION = 0.65
# PhysX uses the conservative minimum combine rule for the pad/shell pair, so
# the pre-calibration effective coefficients are governed by the plastic shell.
ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT = BATTERY_SHELL_STATIC_FRICTION
ROBOTIQ_GRASP_DESIGN_ACCELERATION = 3.0
ROBOTIQ_GRASP_SAFETY_FACTOR = 2.0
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
AXIAL_CONTACT_MAX_DOWN_STEP = 0.000002
AXIAL_ADMITTANCE_MAX_UP_STEP = 0.00015
AXIAL_ADMITTANCE_MASS = 2.0
AXIAL_ADMITTANCE_DAMPING = 80.0
AXIAL_ADMITTANCE_STIFFNESS = 0.0
AXIAL_ADMITTANCE_DT = 1.0 / 60.0
AXIAL_ADMITTANCE_MAX_VELOCITY = 0.006
AXIAL_ADMITTANCE_MAX_STEP = 0.00012
AXIAL_ADMITTANCE_FORCE_DEADBAND = 0.15
# The compliant base starts with a continuous millinewton-scale response.  Use
# a 5 mN onset threshold so that the controller leaves the fixed-reference
# pre-contact crawl before the material is appreciably compressed.  This is
# only a phase-switch threshold; the 5 N target and 30 N hard limit are intact.
AXIAL_FIRST_CONTACT_THRESHOLD = 0.005
AXIAL_FIRST_CONTACT_TRANSITION_STEPS = 10
AXIAL_FIRST_CONTACT_UNLOAD_THRESHOLD = 8.0
AXIAL_CONTACT_ONSET_UNLOAD_THRESHOLD = 1.0
AXIAL_CONTACT_ONSET_FILTER_RELEASE = 1.0
AXIAL_FIRST_CONTACT_UP_STEP = 0.00015
AXIAL_FIRST_CONTACT_DESCENT_VELOCITY = -0.00020
AXIAL_PRECONTACT_BOTTOM_HEIGHT = 0.0025
AXIAL_PRECONTACT_VELOCITY_FILTER_ALPHA = 0.20
AXIAL_PRECONTACT_MAX_DESCENT_VELOCITY = -0.00030
AXIAL_PRECONTACT_DOWN_STEP = 0.000002
AXIAL_PRECONTACT_SETTLE_STEPS = 12
GRIPPER_BAY_CONTACT_MAX_SAFE = 1.0
ANAFI_CARRIER_CONTACT_MAX_SAFE = 1.0
OLD_EXTRACTION_MAX_CENTER_ERROR = 0.003
OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE = 10.0
NEW_REGRASP_ENTRY_SLOWDOWN_DISTANCE = 0.005
NEW_REGRASP_FREE_INSERT_STEP = 0.00050
NEW_REGRASP_ENTRY_INSERT_STEP = 0.00012
NEW_REGRASP_CONTACT_UNLOAD_STEP = 0.00008
NEW_REGRASP_CENTERING_STEP = 0.00015
NEW_REGRASP_SUPPORT_STEP = 0.00001
NEW_REGRASP_SUPPORT_FORCE_TOLERANCE = 1.5
NEW_REGRASP_SUPPORT_FILTER_ALPHA = 0.10
NEW_REGRASP_SUPPORT_CONTACT_THRESHOLD = 0.50
NEW_REGRASP_AXIAL_READY_FORCE = 3.0
NEW_REGRASP_CONSTRAINED_SIDE_FORCE = 5.0
NEW_REGRASP_LEVEL_POSITION_STEP = 0.00005
NEW_REGRASP_LEVEL_X_RECOVERY_STEP = 0.00008
NEW_REGRASP_LEVEL_CENTER_TOLERANCE = 0.0005
NEW_REGRASP_LEVEL_SUPPORT_FORCE_MAX = 1.0
NEW_REGRASP_LEVEL_ANGLE_STEP = np.deg2rad(0.10)
NEW_REGRASP_LEVEL_ATTITUDE_Z_GUARD = 8.0
NEW_REGRASP_INSERT_Z_GUARD = 7.0
NEW_REGRASP_INSERT_Z_RELEASE_FORCE = 6.5
NEW_REGRASP_INSERT_Z_UNLOAD_RELEASE_STEPS = 3
NEW_REGRASP_INSERT_PRECONTACT_Z_UNLOAD_STEP = 0.00004
NEW_REGRASP_INSERT_PRECONTACT_Z_UNLOAD_MAX_STEP = 0.00016
NEW_REGRASP_INSERT_SLOWDOWN_DISTANCE = 0.020
NEW_REGRASP_INSERT_SLOW_STEP = 0.00008
NEW_REGRASP_INSERT_FINE_DISTANCE = 0.012
NEW_REGRASP_INSERT_FINE_STEP = 0.00001
NEW_REGRASP_INSERT_MICRO_DISTANCE = 0.006
NEW_REGRASP_INSERT_MICRO_STEP = 0.000005
NEW_REGRASP_INSERT_MICRO_IK_TOLERANCE = 0.0000025
NEW_REGRASP_INSERT_CONTACT_THRESHOLD = 0.50
NEW_REGRASP_INSERT_CONTACT_SEARCH_STEP = 0.000005
NEW_REGRASP_INSERT_CONTACT_SEARCH_MAX_LEAD = 0.00001
# TGS contact constraints permit a small transient proxy overlap while
# resolving a guided extraction.  Treat up to 2 mm as solver compliance only;
# the independent 10 N side-force ceiling remains the physical safety guard.
GUIDE_SOLVER_PENETRATION_MAX_SAFE = 0.002
# Measured deterministic XY displacement caused by opening the physical fingers.
# The pre-release target is biased in the opposite direction so that the battery
# settles at the bay center after contact forces disappear.
NEW_BATTERY_RELEASE_SHIFT = np.zeros(2)
INSERTION_ENTRY_BIAS = np.zeros(2)

# The flange local +Z points down in the world at this orientation.
TOOL_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))


def tool_position_for_object(
    object_center: np.ndarray,
    clearance: float = 0.0,
    grasp_point_offset: np.ndarray = BATTERY_GRASP_POINT_OFFSET,
) -> np.ndarray:
    """Return flange position with fingertips on the upper cassette grip zone."""
    result = object_center.copy() + grasp_point_offset
    result[2] += BATTERY_GRASP_POINT_Z_OFFSET + FLANGE_TO_GRIP_POINT_OFFSET + clearance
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


def validate_static_workcell_layout() -> None:
    """Verify service stations remain outside the audited carrier envelope."""
    carrier_min_xy = ANAFI_BODY_WORLD_MIN[:2]
    carrier_max_xy = ANAFI_BODY_WORLD_MAX[:2]

    def rectangle_clearance(center_xy: np.ndarray, size_xy: np.ndarray) -> float:
        station_min = center_xy - size_xy / 2.0
        station_max = center_xy + size_xy / 2.0
        gap_x = max(
            float(carrier_min_xy[0] - station_max[0]),
            float(station_min[0] - carrier_max_xy[0]),
            0.0,
        )
        gap_y = max(
            float(carrier_min_xy[1] - station_max[1]),
            float(station_min[1] - carrier_max_xy[1]),
            0.0,
        )
        if gap_x == 0.0 and gap_y == 0.0:
            return 0.0
        return float(np.hypot(gap_x, gap_y))

    recycle_clearance = rectangle_clearance(
        RECYCLE_POSITION[:2], RECYCLE_TRAY_SIZE[:2]
    )
    new_stand_clearance = rectangle_clearance(
        NEW_BATTERY_POSITION[:2], NEW_BATTERY_STAND_SIZE[:2]
    )
    exposed_grip_x = BATTERY_BAY_POSITION[0] + BATTERY_GRASP_POINT_OFFSET[0]
    body_grip_clearance = ANAFI_BODY_WORLD_MIN[0] - (
        exposed_grip_x + FINGER_WIDTH / 2.0
    )
    if body_grip_clearance < 0.005:
        raise RuntimeError(
            "ANAFI rear grip zone has less than 5 mm body clearance: "
            f"{body_grip_clearance * 1000.0:.2f} mm"
        )
    if min(recycle_clearance, new_stand_clearance) < ANAFI_WORKCELL_MIN_STATIC_CLEARANCE:
        raise RuntimeError(
            "A battery service station overlaps the ANAFI workcell envelope: "
            f"recycle={recycle_clearance * 1000.0:.1f} mm, "
            f"new={new_stand_clearance * 1000.0:.1f} mm"
        )
    print(
        "STATIC_LAYOUT_AUDIT: PASS "
        f"rear_grip_body_clearance_mm={body_grip_clearance * 1000.0:.2f} "
        f"recycle_carrier_clearance_mm={recycle_clearance * 1000.0:.1f} "
        f"new_stand_carrier_clearance_mm={new_stand_clearance * 1000.0:.1f} "
        f"carrier_xy_min={np.round(carrier_min_xy, 4)} "
        f"carrier_xy_max={np.round(carrier_max_xy, 4)}"
    )


def battery_model_summary() -> dict[str, float]:
    """Return the active battery/bay parameters used by the controller.

    Step 20 keeps the battery as a parameterized engineering-equivalent pack
    because the final UAV and battery pack are not fixed yet.  Centralizing
    these values makes the simulation assumptions explicit and gives a
    checklist for replacing the model with a real battery CAD/measurement set.
    """
    return {
        "battery_visual_length_m": float(ANAFI_BATTERY_VISUAL_SIZE[0]),
        "battery_visual_width_m": float(ANAFI_BATTERY_VISUAL_SIZE[1]),
        "battery_visual_height_m": float(ANAFI_BATTERY_VISUAL_SIZE[2]),
        "battery_proxy_length_m": float(BATTERY_SIZE[0]),
        "battery_proxy_width_m": float(BATTERY_SIZE[1]),
        "battery_proxy_height_m": float(BATTERY_SIZE[2]),
        "battery_mass_kg": float(ARGS.battery_mass),
        "battery_grasp_offset_x_m": float(BATTERY_GRASP_POINT_OFFSET[0]),
        "bay_clearance_m": float(BATTERY_BAY_CLEARANCE),
        "bay_guide_height_m": float(BATTERY_BAY_GUIDE_HEIGHT),
        "bay_chamfer_height_m": float(BATTERY_BAY_CHAMFER_HEIGHT),
        "bay_chamfer_outset_m": float(BATTERY_BAY_CHAMFER_OUTSET),
        "bay_rail_height_m": float(BATTERY_BAY_RAIL_HEIGHT),
        "bay_latch_height_m": float(BATTERY_BAY_LATCH_HEIGHT),
        "bay_base_contact_stiffness_n_m": float(BAY_BASE_CONTACT_STIFFNESS),
        "bay_base_contact_damping_ns_m": float(BAY_BASE_CONTACT_DAMPING),
        "preentry_bottom_clearance_m": float(ENTRY_HOVER_BOTTOM_CLEARANCE),
        "old_extraction_bottom_clearance_m": float(OLD_EXTRACTION_CLEAR_BOTTOM_CLEARANCE),
        "seat_lateral_tolerance_m": float(BATTERY_SEATED_XY_TOLERANCE),
        "seat_axial_tolerance_m": float(BATTERY_SEATED_Z_TOLERANCE),
        "seat_yaw_tolerance_rad": float(BATTERY_SEATED_YAW_TOLERANCE),
        "grasp_slip_limit_m": float(GRASP_SLIP_MAX_SAFE),
    }


def quaternion_yaw(quaternion: np.ndarray) -> float:
    """Return world-frame yaw from a scalar-first quaternion."""
    w, x, y, z = quaternion
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def battery_bay_clearance_yz(position: np.ndarray, quaternion: np.ndarray) -> tuple[float, float, float]:
    """Return minimum YZ clearance from the pack to the horizontal guide."""
    rotation = quats_to_rot_matrices(quaternion)
    local_half = 0.5 * BATTERY_SIZE
    projected_half_y = float(np.abs(rotation[1, :]) @ local_half)
    projected_half_z = float(np.abs(rotation[2, :]) @ local_half)
    inner_y = local_half[1] + BATTERY_BAY_CLEARANCE
    inner_z = local_half[2] + BATTERY_BAY_CLEARANCE
    delta = np.asarray(position[1:3]) - BATTERY_BAY_POSITION[1:3]
    clearance_y = inner_y - abs(float(delta[0])) - projected_half_y
    clearance_z = inner_z - abs(float(delta[1])) - projected_half_z
    return min(clearance_y, clearance_z), clearance_y, clearance_z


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
        return INSERTION_AXIS * half_x
    if label == "left_finger":
        return np.array([0.0, half_y, 0.0])
    if label == "right_finger":
        return np.array([0.0, -half_y, 0.0])
    if label == "x_minus":
        return np.array([-half_x, 0.0, 0.0])
    if label == "x_plus":
        return np.array([half_x, 0.0, 0.0])
    if label == "x_minus_chamfer":
        return np.array([-half_x, 0.0, half_z])
    if label == "x_plus_chamfer":
        return np.array([half_x, 0.0, half_z])
    if label.startswith("y_minus"):
        x_sign = -1.0 if "_left" in label else 1.0
        z = half_z if "chamfer" in label else 0.0
        if "_rail" in label:
            z = -half_z
        return np.array([x_sign * 0.5 * half_x, -half_y, z])
    if label.startswith("y_plus"):
        x_sign = -1.0 if "_left" in label else 1.0
        z = half_z if "chamfer" in label else 0.0
        if "_rail" in label:
            z = -half_z
        return np.array([x_sign * 0.5 * half_x, half_y, z])
    if label.startswith("z_minus"):
        return np.array([0.0, 0.0, -half_z])
    if label.startswith("z_plus"):
        return np.array([0.0, 0.0, half_z])
    if label == "latch_x_minus":
        return np.array([-half_x, 0.0, 0.5 * half_z])
    if label == "latch_x_plus":
        return np.array([half_x, 0.0, 0.5 * half_z])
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


def limited_level_correction(quaternion: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    """Return a bounded world rotation that levels roll/pitch while preserving yaw.

    A battery placed on the recycle marker only needs its local vertical axis
    aligned with world Z; unlike insertion, its yaw is unconstrained.
    """
    rotation = quats_to_rot_matrices(np.asarray(quaternion, dtype=float))
    local_z_world = rotation[:, 2]
    world_z = np.array([0.0, 0.0, 1.0])
    angle = float(np.arccos(np.clip(np.dot(local_z_world, world_z), -1.0, 1.0)))
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), 0.0
    axis = np.cross(local_z_world, world_z)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), angle
    step = min(angle, max_angle)
    axis /= axis_norm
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


def audit_physics_material_binding(prim_path: str, expected_material_path: str) -> None:
    """Fail early if a collision prim is not bound to its declared material."""
    prim = get_current_stage().GetPrimAtPath(prim_path)
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    material_prim = material.GetPrim() if material else Usd.Prim()
    actual_path = str(material_prim.GetPath()) if material_prim.IsValid() else ""
    if actual_path != expected_material_path:
        raise RuntimeError(
            f"Physics material binding mismatch for {prim_path}: "
            f"expected {expected_material_path}, got {actual_path or '<none>'}"
        )
    material_api = UsdPhysics.MaterialAPI(material_prim)
    physx_material_api = PhysxSchema.PhysxMaterialAPI(material_prim)
    print(
        "PHYSICS_MATERIAL_AUDIT: PASS "
        f"prim={prim_path} material={actual_path} "
        f"mu={float(material_api.GetStaticFrictionAttr().Get()):.2f}/"
        f"{float(material_api.GetDynamicFrictionAttr().Get()):.2f} "
        f"combine={physx_material_api.GetFrictionCombineModeAttr().Get()}"
    )


def add_official_anafi_battery_visual(battery_path: str) -> None:
    """Attach Parrot's separated factory battery mesh to a physical proxy."""
    if not LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH.is_file():
        raise FileNotFoundError(
            f"ANAFI battery visual USD not found: {LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH}"
        )
    visual_path = f"{battery_path}/OfficialAnafiBatteryVisual"
    asset_path = f"{visual_path}/Asset"
    stage = get_current_stage()
    wrapper = UsdGeom.Xform.Define(stage, visual_path)
    add_reference_to_stage(str(LOCAL_ANAFI_BATTERY_VISUAL_USD_PATH), asset_path)
    normalized_translation = -ANAFI_BATTERY_VISUAL_LOCAL_CENTER / BATTERY_SIZE
    inverse_parent_scale = 1.0 / BATTERY_SIZE
    wrapper.AddTranslateOp().Set(
        Gf.Vec3d(*[float(value) for value in normalized_translation])
    )
    wrapper.AddScaleOp().Set(Gf.Vec3f(*[float(value) for value in inverse_parent_scale]))
    visual_prim = wrapper.GetPrim()
    visual_prim.SetCustomDataByKey("source", "Parrot ANAFI Ai official STEP battery assembly")
    visual_prim.SetCustomDataByKey("physicsAuthority", "parent inset cuboid")


def add_anafi_ai_carrier() -> list[str]:
    """Load the official empty body and its simplified static collision mesh."""
    for path in (LOCAL_ANAFI_BODY_VISUAL_USD_PATH, LOCAL_ANAFI_BODY_COLLISION_USD_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"ANAFI body asset not found: {path}")

    add_reference_to_stage(str(LOCAL_ANAFI_BODY_VISUAL_USD_PATH), ANAFI_VISUAL_ROOT_PATH)
    add_reference_to_stage(str(LOCAL_ANAFI_BODY_COLLISION_USD_PATH), ANAFI_COLLISION_ROOT_PATH)
    SingleXFormPrim(ANAFI_VISUAL_ROOT_PATH).set_world_pose(position=ANAFI_CARRIER_ROOT_POSITION)
    SingleXFormPrim(ANAFI_COLLISION_ROOT_PATH).set_world_pose(position=ANAFI_CARRIER_ROOT_POSITION)

    stage = get_current_stage()
    collision_root = stage.GetPrimAtPath(ANAFI_COLLISION_ROOT_PATH)
    collision_paths: list[str] = []
    for prim in Usd.PrimRange(collision_root):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
            collision_paths.append(str(prim.GetPath()))
    if not collision_paths:
        raise RuntimeError("ANAFI collision asset contains no mesh")
    UsdGeom.Imageable(collision_root).MakeInvisible()
    print(
        "ANAFI Ai carrier configured: "
        f"official_empty_body={LOCAL_ANAFI_BODY_VISUAL_USD_PATH.name}, "
        f"static_collision_meshes={len(collision_paths)}, "
        f"root={np.round(ANAFI_CARRIER_ROOT_POSITION, 5)}"
    )
    return collision_paths


def add_anafi_horizontal_guides(
    world: World,
    stop_contact_material: PhysicsMaterial,
) -> list[str]:
    """Create hidden +X guide/stop proxies aligned with the official bay."""
    cx = BATTERY_BAY_GUIDE_CENTER_X
    cy = BATTERY_BAY_POSITION[1]
    cz = BATTERY_BAY_POSITION[2]
    wall = BATTERY_BAY_WALL_THICKNESS
    inner_y = BATTERY_SIZE[1] / 2.0 + BATTERY_BAY_CLEARANCE
    inner_z = BATTERY_SIZE[2] / 2.0 + BATTERY_BAY_CLEARANCE
    guide_length = BATTERY_BAY_GUIDE_LENGTH
    proxy_color = np.array([0.16, 0.22, 0.30])

    world.scene.add(
        FixedCuboid(
            prim_path=BAY_BASE_PATH,
            name="anafi_insertion_stop",
            position=np.array([BATTERY_BAY_STOP_INNER_X + wall / 2.0, cy, cz]),
            scale=np.array([wall, 2.0 * inner_y, 2.0 * inner_z]),
            color=proxy_color,
            physics_material=stop_contact_material,
        )
    )
    for label, sign in (("YMinusGuide", -1.0), ("YPlusGuide", 1.0)):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/BatteryBay/{label}",
                name=f"anafi_{label.lower()}",
                position=np.array([cx, cy + sign * (inner_y + wall / 2.0), cz]),
                scale=np.array([guide_length, wall, 2.0 * inner_z + 2.0 * wall]),
                color=proxy_color,
            )
        )
    for label, sign in (("ZMinusGuide", -1.0), ("ZPlusGuide", 1.0)):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/BatteryBay/{label}",
                name=f"anafi_{label.lower()}",
                position=np.array([cx, cy, cz + sign * (inner_z + wall / 2.0)]),
                scale=np.array([guide_length, 2.0 * inner_y, wall]),
                color=proxy_color,
            )
        )

    world.scene.add(
        FixedCuboid(
            prim_path="/World/AnafiServicePlatform",
            name="anafi_service_platform",
            position=SERVICE_PLATFORM_POSITION,
            scale=SERVICE_PLATFORM_SIZE,
            color=np.array([0.12, 0.14, 0.17]),
        )
    )
    latch = UsdGeom.Cube.Define(get_current_stage(), LATCH_ACTUATOR_PATH)
    latch.CreateSizeAttr(1.0)
    latch.CreateDisplayColorAttr([Gf.Vec3f(0.92, 0.48, 0.08)])
    latch_xform = UsdGeom.XformCommonAPI(latch)
    latch_xform.SetTranslate(Gf.Vec3d(*[float(value) for value in LATCH_ACTUATOR_RETRACTED]))
    latch_xform.SetScale(Gf.Vec3f(0.016, 0.012, 0.010))
    latch.GetPrim().SetCustomDataByKey("role", "kinematic release-button actuator proxy")

    carrier_collision_paths = add_anafi_ai_carrier()
    for collision_path in (BAY_BASE_PATH, *BAY_CONTACT_PATHS):
        set_prim_visible(collision_path, False)
    return carrier_collision_paths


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


def configure_rizon_flange_explicit_inertia() -> None:
    """Make Isaac's audited effective fallback for the empty flange explicit."""
    stage = get_current_stage()
    flange_prim = stage.GetPrimAtPath(END_EFFECTOR_PRIM_PATH)
    if not flange_prim.IsValid():
        raise RuntimeError(f"Rizon flange prim not found: {END_EFFECTOR_PRIM_PATH}")
    mass_api = UsdPhysics.MassAPI.Apply(flange_prim)
    mass_api.CreateMassAttr().Set(RIZON_FLANGE_EXPLICIT_MASS)
    mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    mass_api.CreateDiagonalInertiaAttr().Set(
        Gf.Vec3f(
            RIZON_FLANGE_EXPLICIT_INERTIA,
            RIZON_FLANGE_EXPLICIT_INERTIA,
            RIZON_FLANGE_EXPLICIT_INERTIA,
        )
    )
    mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    print(
        "Rizon flange explicit inertia configured: "
        f"mass={RIZON_FLANGE_EXPLICIT_MASS:.3f} kg, "
        f"diagonal={RIZON_FLANGE_EXPLICIT_INERTIA:.3f} kg*m^2"
    )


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
    """Robotiq 2F-85 contact model driven by force-limited prismatic pads.

    The public command methods intentionally mirror the real Robotiq command
    vocabulary: open, close, move-to-width, speed and force.  The simplified
    collision pads are co-located with the imported 2F-85 visible fingertips,
    use a conservative rubber/plastic friction pair and obey the commanded
    total clamp-force limit.  They remain parameterized so measured hardware
    material data can replace the pre-calibration coefficients later.
    """

    backend_name = "isaacsim_force_limited_friction_contact"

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
        self.measured_aperture = GRIPPER_OPEN_APERTURE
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
        self.sync_visual_to_aperture(self.measured_aperture)

    def open_step(self, max_delta: float | None = None) -> None:
        self.command_open()
        self._advance_aperture_toward_target(
            max_delta
            if max_delta is not None
            else (GRIPPER_OPEN_APERTURE - GRIPPER_CLOSED_APERTURE)
            / (GRIPPER_COMMAND_STEPS / 2)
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

        Width is clamped to the 2F-85 range.  The total Robotiq force command is
        split between the two USD drives; drive gains remain a pre-calibration
        model until force/width data from the physical gripper are available.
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
        # Robotiq reports one total grip-force command.  Split it equally over
        # the two opposed pad drives so the simulation cannot silently use the
        # old fixed 200 N-per-jaw limit.
        per_pad_force_limit = 0.5 * force
        pad_stiffness = per_pad_force_limit / ROBOTIQ_PAD_DESIGN_COMPRESSION
        self.left_drive.GetStiffnessAttr().Set(pad_stiffness)
        self.right_drive.GetStiffnessAttr().Set(pad_stiffness)
        self.left_drive.GetMaxForceAttr().Set(per_pad_force_limit)
        self.right_drive.GetMaxForceAttr().Set(per_pad_force_limit)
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

    def sync_visual_to_aperture(self, measured_aperture: float) -> None:
        """Put visible fingertips on the measured collision-pad contact planes."""
        stage = get_current_stage()
        center_offset = measured_aperture / 2.0 + FINGER_THICKNESS / 2.0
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
        # A real gripper stops on the object before reaching its no-load target.
        # Treat a contacted battery-width aperture as a successful close.
        target_reached = abs(self.measured_aperture - self.target_aperture) <= ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        object_contacted = (
            self.active_command == "close"
            and self.measured_aperture <= ANAFI_BATTERY_VISUAL_SIZE[1] + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        )
        return bool(target_reached or object_contacted)

    def is_holding_width(self) -> bool:
        return self.measured_aperture <= ANAFI_BATTERY_VISUAL_SIZE[1] + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE

    def is_grasping_battery(
        self,
        battery: DynamicCuboid,
        grasp_point_offset: np.ndarray = BATTERY_GRASP_POINT_OFFSET,
    ) -> bool:
        battery_position, battery_orientation = battery.get_world_pose()
        tool_center, _, _ = self.get_tool_center()
        battery_rotation = quats_to_rot_matrices(battery_orientation)
        expected_tool_center = battery_position + battery_rotation @ grasp_point_offset
        center_error = float(np.linalg.norm(expected_tool_center - tool_center))
        width_ready = self.measured_aperture <= BATTERY_SIZE[1] + ROBOTIQ_INTERFACE_WIDTH_TOLERANCE
        return bool(self.collisions_enabled and width_ready and center_error <= 0.020)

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
            "actual_width_m": self.measured_aperture,
            "visual_width_m": self.measured_aperture,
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
        self.measured_aperture = max(
            0.0, float(np.linalg.norm(left_position - right_position) - FINGER_THICKNESS)
        )
        self.sync_visual_to_aperture(self.measured_aperture)
        self.max_mount_error = max(
            self.max_mount_error,
            float(np.linalg.norm((left_position + right_position) / 2.0 - tool_center)),
        )

    def print_fingertip_diagnostics(self, label: str, battery: DynamicCuboid) -> None:
        battery_position, _ = battery.get_world_pose()
        left_position, _ = self.left_finger.get_world_pose()
        right_position, _ = self.right_finger.get_world_pose()
        separation = float(np.linalg.norm(left_position - right_position))
        inner_aperture = max(0.0, separation - FINGER_THICKNESS)
        print(
            f"  {label}: left={np.round(left_position, 4)}, "
            f"right={np.round(right_position, 4)}, battery={np.round(battery_position, 4)}, "
            f"tip separation={separation * 1000.0:.1f} mm, "
            f"inner aperture={inner_aperture * 1000.0:.1f} mm"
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
        battery_carrier_contact_view: RigidContactView,
        gripper_carrier_contact_view: RigidContactView,
        robot_carrier_contact_view: RigidContactView,
    ) -> None:
        self.robot = robot
        self.gripper = gripper
        self.old_battery = old_battery
        self.new_battery = new_battery
        self.old_bay_contact_view = old_bay_contact_view
        self.bay_contact_view = bay_contact_view
        self.gripper_bay_contact_view = gripper_bay_contact_view
        self.battery_carrier_contact_view = battery_carrier_contact_view
        self.gripper_carrier_contact_view = gripper_carrier_contact_view
        self.robot_carrier_contact_view = robot_carrier_contact_view
        self.max_old_extraction_lateral_force = 0.0
        self.max_lateral_bay_force = 0.0
        self.max_axial_bay_force = 0.0
        self.max_gripper_bay_force = 0.0
        self.max_battery_carrier_force = 0.0
        self.max_gripper_carrier_force = 0.0
        self.max_robot_carrier_force = 0.0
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
        self.max_left_pad_normal_force = 0.0
        self.max_right_pad_normal_force = 0.0
        self.min_airborne_pad_normal_force = float("inf")
        self.max_grasp_tangential_force = 0.0
        self.max_friction_utilization = 0.0
        self.max_supported_recycle_axial_unload = 0.0
        self.max_old_extraction_support_drop = 0.0
        self.recycle_support_unload_seen = False
        self.grasp_slip_reference: np.ndarray | None = None
        self.gripper_bay_contact_steps = 0
        self.carrier_contact_steps = {
            "battery": 0,
            "gripper": 0,
            "robot": 0,
        }
        self.min_old_extraction_clearance = float("inf")
        self.min_new_insertion_clearance = float("inf")
        self.lateral_contact_steps = 0
        self.filtered_axial_force = 0.0
        self.filtered_regrasp_support_force = 0.0
        self.regrasp_support_contact_seen = False
        self.horizontal_axial_contact_seen = False
        self.horizontal_contact_search_started = False
        self.horizontal_precontact_fine_started = False
        self.horizontal_contact_search_target_x: float | None = None
        self.horizontal_contact_search_hold_x: float | None = None
        self.horizontal_precontact_z_unload_latched = False
        self.horizontal_precontact_z_release_steps = 0
        self.horizontal_precontact_x_hold: float | None = None
        self.horizontal_precontact_progress_x: float | None = None
        self.horizontal_last_observed_z_support = float("nan")
        self.horizontal_last_target_dx = float("nan")
        self.horizontal_last_target_dz = float("nan")
        self.horizontal_last_z_unload_step = 0.0
        self.horizontal_last_z_unload_latched = False
        self.horizontal_last_x_hold_error = float("nan")
        self.horizontal_last_action_applied = False
        self.horizontal_last_ik_mode = "none"
        self.horizontal_last_raw_ik_fk_dx = float("nan")
        self.horizontal_last_clipped_ik_fk_dx = float("nan")
        self.horizontal_last_raw_joint_step_max = float("nan")
        self.horizontal_last_clipped_joint_step_max = float("nan")
        self.horizontal_last_commanded_joint_positions: np.ndarray | None = None
        self.horizontal_last_commanded_joint_step: np.ndarray | None = None
        self.horizontal_trace_previous_flange_x: float | None = None
        self.horizontal_trace_previous_battery_x: float | None = None
        self.horizontal_trace_previous_joint_positions: np.ndarray | None = None
        dof_properties = robot.dof_properties
        self.robot_dof_max_efforts = np.asarray(
            dof_properties["maxEffort"], dtype=float
        )
        self.robot_dof_max_velocities = np.asarray(
            dof_properties["maxVelocity"], dtype=float
        )
        self.regrasp_level_hold_battery_x: float | None = None
        self.axial_trace_rows: list[dict[str, float | int | bool | str]] = []
        self.contact_breakdown_rows: list[dict[str, float | int | bool | str]] = []
        self.last_insert_battery_z: float | None = None
        self.current_insert_battery_vz = 0.0
        self.axial_precontact_target_z: float | None = None
        self.axial_precontact_stable_steps = 0
        self.recycle_hold_position: np.ndarray | None = None
        self.recycle_hold_orientation: np.ndarray | None = None
        self.recycle_descent_reference_position: np.ndarray | None = None
        self.last_recycle_battery_position: np.ndarray | None = None
        self.recycle_position_history: list[np.ndarray] = []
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
            "lift_old": tool_position_for_object(EXTRACTED_BATTERY_POSITION, APPROACH_CLEARANCE),
            "transfer_old": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "descend_recycle": tool_position_for_object(RECYCLE_POSITION, 0.002),
            "retreat_recycle": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "approach_new": tool_position_for_object(
                NEW_BATTERY_POSITION, APPROACH_CLEARANCE, NEW_BATTERY_CENTER_GRASP_OFFSET
            ),
            "descend_new": tool_position_for_object(
                NEW_BATTERY_POSITION, grasp_point_offset=NEW_BATTERY_CENTER_GRASP_OFFSET
            ),
            "lift_new": tool_position_for_object(
                NEW_BATTERY_POSITION, APPROACH_CLEARANCE, NEW_BATTERY_CENTER_GRASP_OFFSET
            ),
            "transfer_new": tool_position_for_object(
                PRE_ENTRY_BATTERY_POSITION,
                APPROACH_CLEARANCE,
                NEW_BATTERY_CENTER_GRASP_OFFSET,
            ),
            "descend_bay": tool_position_for_object(PRE_ENTRY_BATTERY_POSITION),
            "retreat_bay": tool_position_for_object(PRE_ENTRY_BATTERY_POSITION, APPROACH_CLEARANCE),
        }
        self.MOTION_STATES = set(self.targets)
        self.sequence = [
            "approach_old",
            "descend_old",
            "align_old",
            "close_old",
            "release_latch",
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
            "partial_insert_new",
            "open_new_for_regrasp",
            "align_new_regrasp",
            "close_new_regrasp",
            "level_new_regrasp",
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
        self.grasp_flange_position: np.ndarray | None = None
        self.grasp_flange_orientation: np.ndarray | None = None
        print(f"STATE -> {self.state}")

    def _active_battery(self) -> DynamicCuboid:
        return self.old_battery if self.state.endswith("old") or self.state in {
            "release_latch", "extract_old", "lift_old", "transfer_old", "descend_recycle", "correct_old_recycle", "open_old"
        } else self.new_battery

    def _pick_position(self) -> np.ndarray:
        return BATTERY_BAY_POSITION if "old" in self.state else NEW_BATTERY_POSITION

    def _expected_grasp_point_offset(self) -> np.ndarray:
        if self.state == "close_new":
            return NEW_BATTERY_CENTER_GRASP_OFFSET
        return BATTERY_GRASP_POINT_OFFSET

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
        if self.state == "partial_insert_new":
            self.filtered_regrasp_support_force = 0.0
            self.regrasp_support_contact_seen = False
        if self.state == "level_new_regrasp":
            self.regrasp_level_hold_battery_x = None
        if self.state == "descend_recycle":
            self.recycle_hold_position = None
            self.recycle_hold_orientation = None
            self.recycle_descent_reference_position = None
            self.last_recycle_battery_position = None
            self.recycle_position_history = []
        if self.state == "force_insert_new":
            self.filtered_axial_force = 0.0
            self.lateral_contact_steps = 0
            self.horizontal_axial_contact_seen = False
            self.horizontal_contact_search_started = False
            self.horizontal_precontact_fine_started = False
            self.horizontal_contact_search_target_x = None
            self.horizontal_contact_search_hold_x = None
            self.horizontal_precontact_z_unload_latched = False
            self.horizontal_precontact_z_release_steps = 0
            self.horizontal_precontact_x_hold = None
            self.horizontal_precontact_progress_x = None
            self.horizontal_last_observed_z_support = float("nan")
            self.horizontal_last_target_dx = float("nan")
            self.horizontal_last_target_dz = float("nan")
            self.horizontal_last_z_unload_step = 0.0
            self.horizontal_last_z_unload_latched = False
            self.horizontal_last_x_hold_error = float("nan")
            self.horizontal_last_action_applied = False
            self.horizontal_last_ik_mode = "none"
            self.horizontal_last_raw_ik_fk_dx = float("nan")
            self.horizontal_last_clipped_ik_fk_dx = float("nan")
            self.horizontal_last_raw_joint_step_max = float("nan")
            self.horizontal_last_clipped_joint_step_max = float("nan")
            self.horizontal_last_commanded_joint_positions = None
            self.horizontal_last_commanded_joint_step = None
            self.horizontal_trace_previous_flange_x = None
            self.horizontal_trace_previous_battery_x = None
            self.horizontal_trace_previous_joint_positions = None
            self.last_insert_battery_z = None
            self.current_insert_battery_vz = 0.0
            self.axial_precontact_target_z = None
            self.axial_precontact_stable_steps = 0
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
        left_position, left_orientation = self.gripper.left_finger.get_world_pose()
        right_position, _ = self.gripper.right_finger.get_world_pose()
        pad_center = 0.5 * (left_position + right_position)
        pad_rotation = quats_to_rot_matrices(left_orientation)
        # Slip is relative motion inside the physical contact pair.  Refer it
        # to the measured pad midpoint/frame, not the ideal flange TCP: the
        # prismatic proxy can deflect or lag as a whole without the battery
        # moving relative to either pad.
        return pad_rotation.T @ (battery_position - pad_center)

    def _reset_grasp_slip_reference(self, battery: DynamicCuboid) -> None:
        self.grasp_slip_reference = self._battery_tool_offset(battery)

    def _finger_contact_metrics(self, battery: DynamicCuboid) -> dict[str, float]:
        """Measure opposed pad normal load and tangential friction demand."""
        view = self.old_bay_contact_view if battery is self.old_battery else self.bay_contact_view
        force_matrix = np.asarray(
            view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        left_force = force_matrix[1]
        right_force = force_matrix[2]
        left_position, _ = self.gripper.left_finger.get_world_pose()
        right_position, _ = self.gripper.right_finger.get_world_pose()
        pad_axis = right_position - left_position
        pad_axis_norm = float(np.linalg.norm(pad_axis))
        if pad_axis_norm <= 1e-9:
            pad_axis = np.array([0.0, -1.0, 0.0])
        else:
            pad_axis /= pad_axis_norm
        left_normal = abs(float(np.dot(left_force, pad_axis)))
        right_normal = abs(float(np.dot(right_force, pad_axis)))
        left_tangential = float(np.linalg.norm(left_force - np.dot(left_force, pad_axis) * pad_axis))
        right_tangential = float(np.linalg.norm(right_force - np.dot(right_force, pad_axis) * pad_axis))
        tangential = left_tangential + right_tangential
        friction_capacity = (
            ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT
            * ARGS.friction_scale
            * (left_normal + right_normal)
        )
        utilization = tangential / max(friction_capacity, 1e-9)
        required_per_pad = (
            ROBOTIQ_GRASP_SAFETY_FACTOR
            * ARGS.battery_mass
            * (9.81 + ROBOTIQ_GRASP_DESIGN_ACCELERATION)
            / max(2.0 * ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT * ARGS.friction_scale, 1e-9)
        )
        grasp_arm = abs(float(self._battery_tool_offset(battery)[0]))
        pad_half_span_x = 0.5 * FINGER_WIDTH
        pitch_moment_capacity = (
            ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT
            * ARGS.friction_scale
            * (left_normal + right_normal)
            * pad_half_span_x
        )
        required_pitch_moment = (
            ROBOTIQ_GRASP_SAFETY_FACTOR
            * ARGS.battery_mass
            * (9.81 + ROBOTIQ_GRASP_DESIGN_ACCELERATION)
            * grasp_arm
        )
        required_total_normal_for_pitch = required_pitch_moment / max(
            ROBOTIQ_PAD_NOMINAL_FRICTION_COEFFICIENT
            * ARGS.friction_scale
            * pad_half_span_x,
            1e-9,
        )
        pad_average_pressure = max(left_normal, right_normal) / max(
            ROBOTIQ_PAD_CONTACT_AREA, 1e-9
        )
        self.gripper.max_estimated_pad_pressure = max(
            self.gripper.max_estimated_pad_pressure, pad_average_pressure
        )
        self.max_estimated_pad_pressure = max(
            self.max_estimated_pad_pressure, pad_average_pressure
        )
        self.max_left_pad_normal_force = max(self.max_left_pad_normal_force, left_normal)
        self.max_right_pad_normal_force = max(self.max_right_pad_normal_force, right_normal)
        self.max_grasp_tangential_force = max(self.max_grasp_tangential_force, tangential)
        self.max_friction_utilization = max(self.max_friction_utilization, utilization)
        return {
            "left_normal_n": left_normal,
            "right_normal_n": right_normal,
            "tangential_n": tangential,
            "friction_capacity_n": friction_capacity,
            "friction_utilization": utilization,
            "required_per_pad_n": required_per_pad,
            "pitch_moment_capacity_nm": pitch_moment_capacity,
            "required_pitch_moment_nm": required_pitch_moment,
            "required_total_normal_for_pitch_n": required_total_normal_for_pitch,
            "pad_average_pressure_pa": pad_average_pressure,
        }

    def _update_grasp_slip(self, battery: DynamicCuboid) -> None:
        if self.grasp_slip_reference is None:
            return
        contact = self._finger_contact_metrics(battery)
        self.min_airborne_pad_normal_force = min(
            self.min_airborne_pad_normal_force,
            contact["left_normal_n"],
            contact["right_normal_n"],
        )
        slip_delta = self._battery_tool_offset(battery) - self.grasp_slip_reference
        battery_position, battery_orientation = battery.get_world_pose()
        _, level_error = limited_upright_correction(battery_orientation, 0.0)
        battery_bottom = float(battery_position[2] - BATTERY_CENTER_Z)
        supported_recycle_unload = bool(
            battery is self.old_battery
            and self.state == "descend_recycle"
            and battery_bottom
            <= RECYCLE_TRAY_TOP_Z + RECYCLE_RELEASE_CLEARANCE + 0.0005
        )
        safety_slip_delta = slip_delta.copy()
        if supported_recycle_unload:
            # Once the old pack reaches the recycle support, relative Z motion
            # is the intended transfer of vertical load from the fingertips to
            # the tray.  Continue enforcing the original 6 mm limit in XY, and
            # record the supported axial unloading separately instead of
            # classifying it as an airborne grasp loss.
            safety_slip_delta[2] = 0.0
            self.max_supported_recycle_axial_unload = max(
                self.max_supported_recycle_axial_unload, abs(float(slip_delta[2]))
            )
            if not self.recycle_support_unload_seen:
                print(
                    "  recycle support engaged; axial pad-relative motion is now "
                    "reported as supported unloading while XY slip remains protected"
                )
                self.recycle_support_unload_seen = True
        slip = float(np.linalg.norm(safety_slip_delta))
        self.max_grasp_slip = max(self.max_grasp_slip, slip)
        if battery is self.old_battery:
            self.max_old_grasp_slip = max(self.max_old_grasp_slip, slip)
        if battery is self.new_battery:
            self.max_new_grasp_slip = max(self.max_new_grasp_slip, slip)
        if slip > GRASP_SLIP_MAX_SAFE:
            left_position, _ = self.gripper.left_finger.get_world_pose()
            right_position, _ = self.gripper.right_finger.get_world_pose()
            self._fail(
                f"Battery slipped in gripper by {slip * 1000.0:.2f} mm; "
                f"safety delta={np.round(safety_slip_delta * 1000.0, 2)} mm; "
                f"raw pad-frame delta={np.round(slip_delta * 1000.0, 2)} mm; "
                f"battery_bottom={battery_bottom * 1000.0:.2f} mm; "
                f"pad_center_z={0.5 * (left_position[2] + right_position[2]) * 1000.0:.2f} mm; "
                f"normal_left/right={contact['left_normal_n']:.2f}/"
                f"{contact['right_normal_n']:.2f} N; "
                f"friction_utilization={contact['friction_utilization']:.2f}; "
                f"pitch_capacity/required={contact['pitch_moment_capacity_nm']:.3f}/"
                f"{contact['required_pitch_moment_nm']:.3f} N*m; "
                f"attitude_error={np.rad2deg(level_error):.2f} deg"
            )

    @staticmethod
    def battery_seating_status(position: np.ndarray, orientation: np.ndarray) -> dict[str, float | bool]:
        # The compliant stop is 2 mm beyond the nominal visual centre and the
        # released horizontal pack rests on the lower guide by the same 2 mm.
        # Evaluate the physically supported seated pose, not the free-space
        # centreline used to define the carrier transform.
        supported_seat_position = BATTERY_BAY_SUPPORTED_SEAT_POSITION
        axial_error = abs(float(np.dot(position - supported_seat_position, INSERTION_AXIS)))
        lateral_delta = position - supported_seat_position
        lateral_delta = lateral_delta - np.dot(lateral_delta, INSERTION_AXIS) * INSERTION_AXIS
        lateral_error = float(np.linalg.norm(lateral_delta))
        yaw_error = abs(float(quaternion_yaw(orientation)))
        bottom_height = float(position[2] - BATTERY_CENTER_Z)
        seated = (
            lateral_error <= BATTERY_SEATED_XY_TOLERANCE
            and axial_error <= BATTERY_SEATED_Z_TOLERANCE
            and yaw_error <= BATTERY_SEATED_YAW_TOLERANCE
        )
        return {
            "axial_error_m": axial_error,
            "lateral_error_m": lateral_error,
            "xy_error_m": lateral_error,
            "z_error_m": axial_error,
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
            lateral_force = force - np.dot(force, INSERTION_AXIS) * INSERTION_AXIS
            self.max_component_force_norm[label] = max(
                self.max_component_force_norm[label], float(np.linalg.norm(force))
            )
            self.max_component_lateral_force[label] = max(
                self.max_component_lateral_force[label], float(np.linalg.norm(lateral_force))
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
            lateral_force = force - np.dot(force, INSERTION_AXIS) * INSERTION_AXIS
            result[f"{label}_force_x_n"] = float(force[0])
            result[f"{label}_force_y_n"] = float(force[1])
            result[f"{label}_force_z_n"] = float(force[2])
            result[f"{label}_force_norm_n"] = float(np.linalg.norm(force))
            result[f"{label}_lateral_force_n"] = float(np.linalg.norm(lateral_force))
        return result

    def _append_horizontal_insertion_traces(
        self,
        *,
        contact_breakdown: dict[str, float],
        battery_position: np.ndarray,
        flange_position: np.ndarray,
        search_target_x: float | None,
        search_command_x: float | None,
        axial_error: float,
        lateral_error_vector: np.ndarray,
        angle_error: float,
        clearance: float,
        clearance_y: float,
        clearance_z: float,
        raw_axial_force: float,
        lateral_force: float,
        z_support_force: float,
        axial_phase: str,
        ik_mode: str,
        active_ik_tolerance: float,
        axial_motion_blocked: bool,
        z_unload_requested: bool,
        z_unload_latched: bool,
        z_latch_just_activated: bool,
        planned_z_unload_step: float,
        precontact_fine_started: bool,
        z_release_steps: int,
        x_hold_error: float,
        precontact_progress_x: float | None,
        in_force_band: bool,
    ) -> None:
        """Record +X insertion diagnostics using axis/lateral semantics."""
        observed_flange_dx = (
            float(flange_position[0] - self.horizontal_trace_previous_flange_x)
            if self.horizontal_trace_previous_flange_x is not None
            else float("nan")
        )
        observed_battery_dx = (
            float(battery_position[0] - self.horizontal_trace_previous_battery_x)
            if self.horizontal_trace_previous_battery_x is not None
            else float("nan")
        )
        current_joint_positions = np.asarray(
            self.robot.get_joint_positions(), dtype=float
        )
        trace_enabled = (
            ARGS.trace_axial_force is not None
            or ARGS.trace_contact_breakdown is not None
        )
        robot_root_position = np.full(3, float("nan"), dtype=float)
        base_link_position = np.full(3, float("nan"), dtype=float)
        base_link_orientation = np.full(4, float("nan"), dtype=float)
        if trace_enabled:
            try:
                robot_root_position, _ = get_world_pose(ROBOT_PRIM_PATH)
                base_link_position, base_link_orientation = get_world_pose(
                    f"{ROBOT_PRIM_PATH}/base_link"
                )
                robot_root_position = np.asarray(robot_root_position, dtype=float)
                base_link_position = np.asarray(base_link_position, dtype=float)
                base_link_orientation = np.asarray(
                    base_link_orientation, dtype=float
                )
            except Exception:
                # Root-pose diagnostics are read-only.  NaNs preserve trace
                # alignment if a future robot asset renames its base body.
                pass
        flange_relative_base = flange_position - base_link_position
        measured_joint_efforts = np.full(
            self.robot_dof_max_efforts.shape, float("nan"), dtype=float
        )
        current_joint_velocities = np.full(
            self.robot_dof_max_velocities.shape, float("nan"), dtype=float
        )
        if trace_enabled:
            try:
                measured_joint_efforts = np.asarray(
                    self.robot.get_measured_joint_efforts(), dtype=float
                )
                current_joint_velocities = np.asarray(
                    self.robot.get_joint_velocities(), dtype=float
                )
            except Exception:
                # Effort diagnostics are read-only; unavailable tensor data
                # must not alter the physical controller.
                pass
        effort_limit_ratios = np.divide(
            np.abs(measured_joint_efforts),
            self.robot_dof_max_efforts,
            out=np.full_like(measured_joint_efforts, float("nan")),
            where=self.robot_dof_max_efforts > 0.0,
        )
        velocity_limit_ratios = np.divide(
            np.abs(current_joint_velocities),
            self.robot_dof_max_velocities,
            out=np.full_like(current_joint_velocities, float("nan")),
            where=self.robot_dof_max_velocities > 0.0,
        )
        if self.horizontal_trace_previous_joint_positions is None:
            observed_joint_step = None
        else:
            observed_joint_step = (
                current_joint_positions
                - self.horizontal_trace_previous_joint_positions
            )
        commanded_joint_step = self.horizontal_last_commanded_joint_step
        commanded_joint_positions = self.horizontal_last_commanded_joint_positions
        if observed_joint_step is None:
            observed_joint_step_norm = float("nan")
            observed_joint_step_max = float("nan")
        else:
            observed_joint_step_norm = float(np.linalg.norm(observed_joint_step))
            observed_joint_step_max = float(np.max(np.abs(observed_joint_step)))
        if commanded_joint_step is None:
            commanded_joint_step_norm = float("nan")
            joint_progress_projection = float("nan")
            joint_direction_cosine = float("nan")
        else:
            commanded_joint_step_norm = float(np.linalg.norm(commanded_joint_step))
            if observed_joint_step is None or commanded_joint_step_norm <= 1.0e-12:
                joint_progress_projection = float("nan")
                joint_direction_cosine = float("nan")
            else:
                joint_dot = float(np.dot(observed_joint_step, commanded_joint_step))
                joint_progress_projection = float(
                    joint_dot / (commanded_joint_step_norm * commanded_joint_step_norm)
                )
                if observed_joint_step_norm <= 1.0e-12:
                    joint_direction_cosine = float("nan")
                else:
                    joint_direction_cosine = float(
                        joint_dot
                        / (observed_joint_step_norm * commanded_joint_step_norm)
                    )
        if commanded_joint_positions is None:
            joint_target_residual_norm = float("nan")
            joint_target_residual_max = float("nan")
        else:
            joint_target_residual = (
                commanded_joint_positions - current_joint_positions
            )
            joint_target_residual_norm = float(np.linalg.norm(joint_target_residual))
            joint_target_residual_max = float(
                np.max(np.abs(joint_target_residual))
            )
        common: dict[str, float | int | bool | str] = {
            "force_insert_step": self.steps_in_state,
            "battery_x_m": float(battery_position[0]),
            "battery_y_m": float(battery_position[1]),
            "battery_z_m": float(battery_position[2]),
            "flange_x_m": float(flange_position[0]),
            "robot_root_x_m": float(robot_root_position[0]),
            "robot_root_y_m": float(robot_root_position[1]),
            "robot_root_z_m": float(robot_root_position[2]),
            "base_link_x_m": float(base_link_position[0]),
            "base_link_y_m": float(base_link_position[1]),
            "base_link_z_m": float(base_link_position[2]),
            "base_link_q_w": float(base_link_orientation[0]),
            "base_link_q_x": float(base_link_orientation[1]),
            "base_link_q_y": float(base_link_orientation[2]),
            "base_link_q_z": float(base_link_orientation[3]),
            "flange_relative_base_x_m": float(flange_relative_base[0]),
            "flange_relative_base_y_m": float(flange_relative_base[1]),
            "flange_relative_base_z_m": float(flange_relative_base[2]),
            "search_target_x_m": (
                float(search_target_x) if search_target_x is not None else float("nan")
            ),
            "search_target_lead_mm": (
                float((search_target_x - flange_position[0]) * 1000.0)
                if search_target_x is not None
                else float("nan")
            ),
            "search_command_x_m": (
                float(search_command_x) if search_command_x is not None else float("nan")
            ),
            "search_command_lead_mm": (
                float((search_command_x - flange_position[0]) * 1000.0)
                if search_command_x is not None
                else float("nan")
            ),
            "axial_error_mm": float(axial_error * 1000.0),
            "lateral_y_error_mm": float(lateral_error_vector[0] * 1000.0),
            "lateral_z_error_mm": float(lateral_error_vector[1] * 1000.0),
            "raw_axial_force_n": float(raw_axial_force),
            "filtered_axial_force_n": float(self.filtered_axial_force),
            "lateral_force_n": float(lateral_force),
            "z_support_force_n": float(z_support_force),
            # These fields align the command applied before the latest
            # physics step with the displacement observed in this row.  The
            # current ik_mode below describes the next command decision.
            "observed_flange_dx_mm": float(observed_flange_dx * 1000.0),
            "observed_battery_dx_mm": float(observed_battery_dx * 1000.0),
            "previous_action_applied": self.horizontal_last_action_applied,
            "previous_ik_mode": self.horizontal_last_ik_mode,
            "previous_target_dx_mm": float(
                self.horizontal_last_target_dx * 1000.0
            ),
            "previous_target_dz_mm": float(
                self.horizontal_last_target_dz * 1000.0
            ),
            "previous_raw_ik_fk_dx_mm": float(
                self.horizontal_last_raw_ik_fk_dx * 1000.0
            ),
            "previous_clipped_ik_fk_dx_mm": float(
                self.horizontal_last_clipped_ik_fk_dx * 1000.0
            ),
            "previous_raw_joint_step_max_rad": float(
                self.horizontal_last_raw_joint_step_max
            ),
            "previous_clipped_joint_step_max_rad": float(
                self.horizontal_last_clipped_joint_step_max
            ),
            "observed_joint_step_norm_rad": observed_joint_step_norm,
            "observed_joint_step_max_rad": observed_joint_step_max,
            "previous_commanded_joint_step_norm_rad": commanded_joint_step_norm,
            "previous_joint_target_residual_norm_rad": joint_target_residual_norm,
            "previous_joint_target_residual_max_rad": joint_target_residual_max,
            "joint_progress_projection": joint_progress_projection,
            "joint_direction_cosine": joint_direction_cosine,
            "measured_joint_effort_norm_nm": float(
                np.linalg.norm(measured_joint_efforts)
            ),
            "measured_joint_effort_max_abs_nm": float(
                np.max(np.abs(measured_joint_efforts))
            ),
            "measured_joint_effort_limit_ratio_max": float(
                np.max(effort_limit_ratios)
            ),
            "joint_velocity_max_abs_rad_s": float(
                np.max(np.abs(current_joint_velocities))
            ),
            "joint_velocity_limit_ratio_max": float(
                np.max(velocity_limit_ratios)
            ),
            "axial_phase": axial_phase,
            "ik_mode": ik_mode,
            "active_ik_tolerance_mm": float(active_ik_tolerance * 1000.0),
            "axial_motion_blocked": axial_motion_blocked,
            "z_unload_requested": z_unload_requested,
            "z_unload_latched": z_unload_latched,
            "z_latch_just_activated": z_latch_just_activated,
            "planned_z_unload_step_mm": float(planned_z_unload_step * 1000.0),
            "precontact_fine_started": precontact_fine_started,
            "z_release_steps": z_release_steps,
            "x_hold_error_mm": float(x_hold_error * 1000.0),
            "precontact_progress_x_m": (
                float(precontact_progress_x)
                if precontact_progress_x is not None
                else float("nan")
            ),
            "precontact_progress_lead_mm": (
                float((precontact_progress_x - flange_position[0]) * 1000.0)
                if precontact_progress_x is not None
                else float("nan")
            ),
            "clearance_mm": float(clearance * 1000.0),
            "clearance_y_mm": float(clearance_y * 1000.0),
            "clearance_z_mm": float(clearance_z * 1000.0),
            "angle_error_deg": float(np.rad2deg(angle_error)),
            "in_force_band": in_force_band,
            "stable_steps": self.stable_steps,
        }
        for index, effort in enumerate(measured_joint_efforts):
            common[f"measured_joint_{index}_effort_nm"] = float(effort)
            common[f"measured_joint_{index}_effort_limit_ratio"] = float(
                effort_limit_ratios[index]
            )
        if ARGS.trace_axial_force is not None:
            self.axial_trace_rows.append(dict(common))
        if ARGS.trace_contact_breakdown is not None:
            contact_row = dict(common)
            contact_row.update(contact_breakdown)
            self.contact_breakdown_rows.append(contact_row)
        self.horizontal_trace_previous_flange_x = float(flange_position[0])
        self.horizontal_trace_previous_battery_x = float(battery_position[0])
        self.horizontal_trace_previous_joint_positions = current_joint_positions.copy()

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
            "bottom_clearance_to_guide_mm": float((battery_bottom - BAY_GUIDE_TOP_Z) * 1000.0),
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
        xy_error = float(np.linalg.norm(BATTERY_BAY_POSITION[:2] - battery_position[:2]))
        _, angle_error = limited_upright_correction(battery_orientation, 0.0)
        self.axial_trace_rows.append(
            {
                "force_insert_step": self.steps_in_state,
                "battery_z_m": float(battery_position[2]),
                "battery_bottom_m": float(battery_bottom),
                "bottom_clearance_to_guide_mm": float((battery_bottom - BAY_GUIDE_TOP_Z) * 1000.0),
                "target_flange_z_m": float(target_flange_z),
                "battery_z_velocity_m_s": float(self.current_insert_battery_vz),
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
            "partial_insert_new",
            "open_new_for_regrasp",
            "align_new_regrasp",
            "close_new_regrasp",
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

    def _check_carrier_contacts(self) -> None:
        """Fail sustained contact with any non-interface part of the carrier."""
        channels = (
            (
                "battery",
                self.battery_carrier_contact_view,
                "max_battery_carrier_force",
            ),
            (
                "gripper",
                self.gripper_carrier_contact_view,
                "max_gripper_carrier_force",
            ),
            (
                "robot",
                self.robot_carrier_contact_view,
                "max_robot_carrier_force",
            ),
        )
        for label, view, maximum_attribute in channels:
            force_matrix = np.asarray(
                view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            contact_force = float(np.linalg.norm(force_matrix, axis=1).sum())
            setattr(
                self,
                maximum_attribute,
                max(float(getattr(self, maximum_attribute)), contact_force),
            )
            self.carrier_contact_steps[label] = (
                self.carrier_contact_steps[label] + 1
                if contact_force > ANAFI_CARRIER_CONTACT_MAX_SAFE
                else 0
            )
            if self.carrier_contact_steps[label] >= 3:
                self._fail(
                    f"Unsafe {label}-ANAFI carrier contact: {contact_force:.2f} N"
                )
                return

    def _step_horizontal_pre_entry(self) -> None:
        """Align the carried pack outside the rear mouth before +X insertion."""
        battery_position, battery_orientation = self.new_battery.get_world_pose()
        battery_error = PRE_ENTRY_BATTERY_POSITION - battery_position
        position_error = float(np.linalg.norm(battery_error))
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation, BATTERY_YAW_MAX_STEP
        )
        battery_front_x = battery_position[0] + BATTERY_SIZE[0] / 2.0
        mouth_gap = BATTERY_BAY_GUIDE_ENTRY_X - battery_front_x
        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        guide_force = force_matrix[3:, :].sum(axis=0)
        guide_force[0] = 0.0
        lateral_force = float(np.linalg.norm(guide_force))
        if lateral_force > 1.0 or mouth_gap <= 0.005:
            self._fail(
                "Pre-entry alignment violated the outside-mouth condition: "
                f"mouth_gap={mouth_gap * 1000.0:.2f} mm, lateral={lateral_force:.2f} N"
            )
            return
        self.stable_steps = (
            self.stable_steps + 1
            if position_error <= 0.0007 and angle_error <= BATTERY_YAW_TOLERANCE
            else 0
        )
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
                battery_position, battery_orientation
            )
            print(
                "  ANAFI horizontal pre-entry: "
                f"position_error={position_error * 1000.0:.2f} mm, "
                f"mouth_gap={mouth_gap * 1000.0:.2f} mm, "
                f"YZ_clearance={clearance * 1000.0:.2f} mm "
                f"(y={clearance_y * 1000.0:.2f}, z={clearance_z * 1000.0:.2f}), "
                f"angle={np.rad2deg(angle_error):.2f} deg"
            )
        if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
            print("  ANAFI pre-entry pose locked outside the official rear bay")
            self._advance()
            return
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        correction = battery_error.copy()
        correction_norm = float(np.linalg.norm(correction))
        if correction_norm > 0.0010:
            correction *= 0.0010 / correction_norm
        target = flange_position + correction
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
                self._fail("IK repeatedly failed during ANAFI pre-entry alignment")
            return
        self.ik_failures = 0
        current = self.robot.get_joint_positions()
        action.joint_positions = current + np.clip(
            action.joint_positions - current, -0.004, 0.004
        )
        self.controller.apply_action(action)

    def _step_horizontal_force_insert(self) -> None:
        """Insert along +X while controlling Y pose, Z support, and axial stop force."""
        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        raw_axial_force = float(abs(np.dot(force_matrix[0], INSERTION_AXIS)))
        guide_force = force_matrix[3:, :].sum(axis=0)
        # For the horizontal cassette, Y is the harmful side-load axis while
        # the lower Z rail legitimately supports gravity.  Keep those contact
        # semantics separate throughout protection, control, and acceptance.
        lateral_force_vector = np.array([0.0, float(guide_force[1]), 0.0])
        lateral_force = abs(float(guide_force[1]))
        z_support_force = abs(float(guide_force[2]))
        self.max_axial_bay_force = max(self.max_axial_bay_force, raw_axial_force)
        self.max_lateral_bay_force = max(self.max_lateral_bay_force, lateral_force)
        self.filtered_axial_force += AXIAL_FORCE_FILTER_ALPHA * (
            raw_axial_force - self.filtered_axial_force
        )
        self.lateral_contact_steps = self.lateral_contact_steps + 1 if lateral_force > 5.0 else 0
        if self.lateral_contact_steps >= 3:
            self._fail(
                f"Unsafe sustained Y contact during horizontal insertion: {lateral_force:.2f} N"
            )
            return
        if raw_axial_force > AXIAL_FORCE_MAX_SAFE:
            self._fail(f"Unsafe +X insertion force: {raw_axial_force:.2f} N")
            return
        if z_support_force >= 8.5:
            component_z = ", ".join(
                f"{label}={float(force_matrix[index + 3, 2]):.2f}"
                for index, label in enumerate(BAY_CONTACT_LABELS)
            )
            print(
                "  ANAFI Z safety diagnostic: "
                f"step={self.steps_in_state}, current_signed_Z={float(guide_force[2]):.2f} N, "
                f"current_abs_Z={z_support_force:.2f} N, "
                f"previous_abs_Z={self.horizontal_last_observed_z_support:.2f} N, "
                f"previous_target_dx={self.horizontal_last_target_dx * 1000.0:.3f} mm, "
                f"previous_target_dz={self.horizontal_last_target_dz * 1000.0:.3f} mm, "
                f"previous_unload={self.horizontal_last_z_unload_step * 1000.0:.3f} mm, "
                f"previous_latched={self.horizontal_last_z_unload_latched}, "
                f"previous_X_hold_error={self.horizontal_last_x_hold_error * 1000.0:.3f} mm, "
                f"components_Z=[{component_z}]"
            )
        if z_support_force > OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE:
            self._fail(
                "Unsafe Z support load during horizontal insertion: "
                f"{z_support_force:.2f} N"
            )
            return

        battery_position, battery_orientation = self.new_battery.get_world_pose()
        clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
            battery_position, battery_orientation
        )
        battery_front_x = battery_position[0] + BATTERY_SIZE[0] / 2.0
        if battery_front_x >= BATTERY_BAY_GUIDE_ENTRY_X:
            self.min_new_insertion_clearance = min(self.min_new_insertion_clearance, clearance)
            if clearance_y < 0.0005 and lateral_force > 0.2:
                self._fail(
                    "ANAFI pack Y clearance collapsed: "
                    f"{clearance_y * 1000.0:.2f} mm, Y_force={lateral_force:.2f} N"
                )
                return

        # Measure the remaining distance to the physical compliant stop, not
        # to the nominal CAD centre 2 mm before it.  This keeps the 4 mm search
        # boundary, logs, force transition, and final seating test consistent.
        axial_error = float(
            BATTERY_BAY_SUPPORTED_SEAT_POSITION[0] - battery_position[0]
        )
        if axial_error <= 0.004:
            self.horizontal_contact_search_started = True
        if (
            self.horizontal_contact_search_started
            and raw_axial_force >= NEW_REGRASP_INSERT_CONTACT_THRESHOLD
        ):
            self.horizontal_axial_contact_seen = True
            self.horizontal_precontact_fine_started = False
            self.horizontal_contact_search_target_x = None
            self.horizontal_contact_search_hold_x = None
            self.horizontal_precontact_progress_x = None
        lateral_error_vector = BATTERY_BAY_POSITION[1:3] - battery_position[1:3]
        lateral_position_error = abs(float(lateral_error_vector[0]))
        support_upper_bound = (
            float(ARGS.battery_mass * 9.81) + NEW_REGRASP_SUPPORT_FORCE_TOLERANCE
        )
        if (
            not self.horizontal_axial_contact_seen
            and axial_error
            <= NEW_REGRASP_INSERT_FINE_DISTANCE + NEW_REGRASP_INSERT_FINE_STEP
        ):
            self.horizontal_precontact_fine_started = True
        precontact_fine_region = (
            not self.horizontal_axial_contact_seen
            and (
                self.horizontal_precontact_fine_started
                or self.horizontal_contact_search_started
            )
        )
        active_z_guard = NEW_REGRASP_INSERT_Z_GUARD
        # A single 7 N switch caused pre-contact X motion to chatter on and off
        # as the raw guide load crossed the threshold.  Latch the unload phase
        # until the support force has stayed below the 7 N guard for three
        # physics steps.  Release only when the final debounce sample is also
        # at or below 6.5 N: a rising 6.83 N third sample previously released
        # X and crossed the 10 N hard limit on the next 0.005 mm micro-step.
        # Unlike the rejected 6 N scheme, the preceding samples need only stay
        # below 7 N, preserving measured progress opportunities.
        # Outside the final pre-contact region, retain the original 7 N guard.
        precontact_z_latch_just_activated = False
        if not precontact_fine_region:
            self.horizontal_precontact_z_unload_latched = False
            self.horizontal_precontact_z_release_steps = 0
            self.horizontal_precontact_x_hold = None
            self.horizontal_precontact_progress_x = None
        elif z_support_force >= active_z_guard:
            precontact_z_latch_just_activated = (
                not self.horizontal_precontact_z_unload_latched
            )
            self.horizontal_precontact_z_unload_latched = True
            self.horizontal_precontact_z_release_steps = 0
        elif self.horizontal_precontact_z_unload_latched:
            if z_support_force < active_z_guard:
                self.horizontal_precontact_z_release_steps += 1
                if (
                    self.horizontal_precontact_z_release_steps
                    >= NEW_REGRASP_INSERT_Z_UNLOAD_RELEASE_STEPS
                    and z_support_force <= NEW_REGRASP_INSERT_Z_RELEASE_FORCE
                ):
                    self.horizontal_precontact_z_unload_latched = False
                    self.horizontal_precontact_z_release_steps = 0
                    self.horizontal_precontact_x_hold = None
            else:
                self.horizontal_precontact_z_release_steps = 0
        support_blocks_axial = (
            z_support_force >= active_z_guard
            or (
                precontact_fine_region
                and self.horizontal_precontact_z_unload_latched
            )
        )
        axial_motion_blocked = support_blocks_axial
        z_unload_requested = (
            z_support_force > support_upper_bound
            and (not precontact_fine_region or support_blocks_axial)
        )
        planned_z_unload_step = 0.0
        if z_unload_requested:
            if precontact_fine_region:
                unload_force_fraction = float(
                    np.clip(
                        (z_support_force - NEW_REGRASP_INSERT_Z_GUARD)
                        / (
                            OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE
                            - NEW_REGRASP_INSERT_Z_GUARD
                        ),
                        0.0,
                        1.0,
                    )
                )
                planned_z_unload_step = (
                    NEW_REGRASP_INSERT_PRECONTACT_Z_UNLOAD_STEP
                    + unload_force_fraction
                    * (
                        NEW_REGRASP_INSERT_PRECONTACT_Z_UNLOAD_MAX_STEP
                        - NEW_REGRASP_INSERT_PRECONTACT_Z_UNLOAD_STEP
                    )
                )
                # A newly latched cycle follows an X micro-step whose contact
                # response can continue for another physics step.  Use the
                # already allowed maximum unload once to arrest that residual
                # motion, then return to the proportional law above.
                if precontact_z_latch_just_activated:
                    planned_z_unload_step = (
                        NEW_REGRASP_INSERT_PRECONTACT_Z_UNLOAD_MAX_STEP
                    )
            else:
                planned_z_unload_step = NEW_REGRASP_CONTACT_UNLOAD_STEP
        if not self.horizontal_contact_search_started:
            axial_phase = "position_approach"
        elif self.horizontal_axial_contact_seen:
            axial_phase = "force_regulation"
        else:
            axial_phase = "contact_search"
        # Both the 0.01 mm X step and the low-load 0.04 mm Z unload are smaller
        # than the default 0.05 mm IK tolerance.  Tighten only the active
        # pre-contact micro-motion: pure X advance, or every latched X-hold
        # cycle, including release debounce frames that need no Z unload.
        fine_axial_ik_active = (
            precontact_fine_region
            and not axial_motion_blocked
            and not self.horizontal_axial_contact_seen
            and lateral_force <= 1.0
        )
        fine_x_hold_ik_active = (
            precontact_fine_region
            and axial_motion_blocked
            and not self.horizontal_axial_contact_seen
            and lateral_force <= 1.0
        )
        fine_precontact_ik_active = (
            fine_axial_ik_active or fine_x_hold_ik_active
        )
        if fine_axial_ik_active:
            fine_ik_mode = "X_advance"
        elif fine_x_hold_ik_active:
            fine_ik_mode = (
                "Z_unload_with_X_hold"
                if z_unload_requested
                else "X_hold_debounce"
            )
        else:
            fine_ik_mode = "default"
        # A 0.010 mm fine step is only twice the previous 0.005 mm solver
        # tolerance and produced about 0.001 mm of measured flange progress per
        # X cycle.  Use the micro tolerance for every pure-X fine-stage move.
        # Use that same 0.0025 mm tolerance for the latched X hold, including
        # release-debounce frames that need no Z unload.  At 0.005 mm those
        # frames still accumulated 2.620 mm of backward flange drift.
        if fine_axial_ik_active:
            active_precontact_ik_tolerance = (
                NEW_REGRASP_INSERT_MICRO_IK_TOLERANCE
            )
        elif fine_precontact_ik_active:
            active_precontact_ik_tolerance = (
                NEW_REGRASP_INSERT_MICRO_IK_TOLERANCE
            )
        else:
            active_precontact_ik_tolerance = 0.00005
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation, 0.35 * BATTERY_YAW_MAX_STEP
        )
        contact_breakdown = self._contact_breakdown(
            force_matrix, battery_position, battery_orientation
        )
        pad_pressure = self.gripper.estimate_pad_pressure(
            contact_breakdown["estimated_tool_pad_force_norm_n"]
        )
        self.max_estimated_pad_pressure = max(self.max_estimated_pad_pressure, pad_pressure)
        in_force_band = (
            abs(self.filtered_axial_force - AXIAL_FORCE_TARGET) <= AXIAL_FORCE_TOLERANCE
            and raw_axial_force > 0.5
            and abs(axial_error) <= 0.004
            and lateral_position_error <= 0.001
            and angle_error <= BATTERY_SEATED_YAW_TOLERANCE
            and lateral_force <= 1.0
            and not support_blocks_axial
        )
        self.stable_steps = self.stable_steps + 1 if in_force_band else 0
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        search_target_x = self.horizontal_contact_search_target_x
        search_target_lead = (
            float(search_target_x - flange_position[0])
            if search_target_x is not None
            else float("nan")
        )
        precontact_x_hold_error = (
            float(self.horizontal_precontact_x_hold - flange_position[0])
            if self.horizontal_precontact_x_hold is not None
            else float("nan")
        )
        if search_target_x is None:
            search_command_x = None
        elif axial_motion_blocked and self.horizontal_contact_search_hold_x is not None:
            search_command_x = self.horizontal_contact_search_hold_x
        else:
            search_command_x = min(
                search_target_x,
                float(flange_position[0]) + NEW_REGRASP_INSERT_CONTACT_SEARCH_MAX_LEAD,
            )
        self._append_horizontal_insertion_traces(
            contact_breakdown=contact_breakdown,
            battery_position=battery_position,
            flange_position=flange_position,
            search_target_x=search_target_x,
            search_command_x=search_command_x,
            axial_error=axial_error,
            lateral_error_vector=lateral_error_vector,
            angle_error=angle_error,
            clearance=clearance,
            clearance_y=clearance_y,
            clearance_z=clearance_z,
            raw_axial_force=raw_axial_force,
            lateral_force=lateral_force,
            z_support_force=z_support_force,
            axial_phase=axial_phase,
            ik_mode=fine_ik_mode,
            active_ik_tolerance=active_precontact_ik_tolerance,
            axial_motion_blocked=axial_motion_blocked,
            z_unload_requested=z_unload_requested,
            z_unload_latched=self.horizontal_precontact_z_unload_latched,
            z_latch_just_activated=precontact_z_latch_just_activated,
            planned_z_unload_step=planned_z_unload_step,
            precontact_fine_started=self.horizontal_precontact_fine_started,
            z_release_steps=self.horizontal_precontact_z_release_steps,
            x_hold_error=precontact_x_hold_error,
            precontact_progress_x=self.horizontal_precontact_progress_x,
            in_force_band=in_force_band,
        )
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            print(
                "  ANAFI hybrid insertion: "
                f"Fx raw={raw_axial_force:.2f} N, filtered={self.filtered_axial_force:.2f} N, "
                f"Y_force={lateral_force:.2f} N, Z_support={z_support_force:.2f} N, "
                f"step={self.steps_in_state}, battery_x={battery_position[0]:.5f} m, "
                f"flange_x={flange_position[0]:.5f} m, "
                f"search_progress_x="
                f"{search_target_x if search_target_x is not None else float('nan'):.5f} m, "
                f"search_progress_lead={search_target_lead * 1000.0:.3f} mm, "
                f"search_command_x="
                f"{search_command_x if search_command_x is not None else float('nan'):.5f} m, "
                f"axial_error={axial_error * 1000.0:.2f} mm, "
                f"axial_phase={axial_phase}, "
                f"IK_tol={active_precontact_ik_tolerance * 1000.0:.4f} mm, "
                f"IK_mode={fine_ik_mode}, "
                f"Z_guard={active_z_guard:.1f} N, "
                f"X_paused_by_Z={axial_motion_blocked}, "
                f"X_hold="
                f"{self.horizontal_precontact_x_hold if self.horizontal_precontact_x_hold is not None else float('nan'):.5f} m, "
                f"X_hold_error={precontact_x_hold_error * 1000.0:.3f} mm, "
                f"X_progress="
                f"{self.horizontal_precontact_progress_x if self.horizontal_precontact_progress_x is not None else float('nan'):.5f} m, "
                f"X_progress_lead="
                f"{((self.horizontal_precontact_progress_x - flange_position[0]) * 1000.0) if self.horizontal_precontact_progress_x is not None else float('nan'):.3f} mm, "
                f"Z_unload_latched={self.horizontal_precontact_z_unload_latched}, "
                f"Z_latch_just_activated={precontact_z_latch_just_activated}, "
                f"Z_unload_cmd={planned_z_unload_step * 1000.0:.3f} mm, "
                f"precontact_fine_started={self.horizontal_precontact_fine_started}, "
                f"Z_release_stable={self.horizontal_precontact_z_release_steps}/"
                f"{NEW_REGRASP_INSERT_Z_UNLOAD_RELEASE_STEPS}, "
                f"YZ_clearance={clearance * 1000.0:.2f} mm "
                f"(y={clearance_y * 1000.0:.2f}, z={clearance_z * 1000.0:.2f})"
            )
        if self.stable_steps >= AXIAL_FORCE_STABLE_STEPS:
            print(
                f"  +X seating force stabilized at {self.filtered_axial_force:.2f} N "
                f"for {AXIAL_FORCE_STABLE_STEPS} steps"
            )
            self._advance()
            return

        target = flange_position.copy()
        if lateral_force > 1.0:
            target += 0.00010 * lateral_force_vector / lateral_force
            target += REMOVAL_AXIS * 0.00005
        else:
            target[1] += float(np.clip(lateral_error_vector[0], -0.00025, 0.00025))
            # The 7 N pre-hard-limit guard freezes the final search at an
            # absolute X reference while Z unloads, so pause cycles cannot
            # erase already accumulated axial progress.
            if axial_motion_blocked:
                if precontact_fine_region and not self.horizontal_axial_contact_seen:
                    if self.horizontal_precontact_x_hold is None:
                        self.horizontal_precontact_x_hold = float(flange_position[0])
                    target[0] = self.horizontal_precontact_x_hold
                elif (
                    self.horizontal_contact_search_started
                    and not self.horizontal_axial_contact_seen
                ):
                    if self.horizontal_contact_search_hold_x is None:
                        self.horizontal_contact_search_hold_x = float(flange_position[0])
                    target[0] = self.horizontal_contact_search_hold_x
            elif not self.horizontal_contact_search_started:
                self.horizontal_precontact_x_hold = None
                self.horizontal_contact_search_target_x = None
                self.horizontal_contact_search_hold_x = None
                # Once the mechanism has entered the final constrained region,
                # keep its X action scale in that safety stage even if contact
                # compliance temporarily pushes the measured battery error
                # back across 12 mm.  The sticky stage already protects the
                # reference and Z latch; it must also prevent a return to the
                # 0.08 mm coarse approach that caused the 6.25 -> 10.27 N jump.
                if precontact_fine_region:
                    axial_position_step = (
                        NEW_REGRASP_INSERT_MICRO_STEP
                        if axial_error <= NEW_REGRASP_INSERT_MICRO_DISTANCE
                        else NEW_REGRASP_INSERT_FINE_STEP
                    )
                elif axial_error <= NEW_REGRASP_INSERT_SLOWDOWN_DISTANCE:
                    axial_position_step = NEW_REGRASP_INSERT_SLOW_STEP
                else:
                    axial_position_step = 0.00025
                if precontact_fine_region:
                    # Keep task progress monotonic across repeated Z-unload
                    # latch episodes.  This reference is distinct from the
                    # per-latch absolute X hold above: it never follows a
                    # regressed flange backward, while the actual command is
                    # still limited to one active axial step per cycle.
                    if self.horizontal_precontact_progress_x is None:
                        self.horizontal_precontact_progress_x = float(
                            flange_position[0]
                        )
                    if self.horizontal_precontact_progress_x <= (
                        float(flange_position[0])
                        + active_precontact_ik_tolerance
                    ):
                        self.horizontal_precontact_progress_x = max(
                            self.horizontal_precontact_progress_x,
                            float(flange_position[0]),
                        ) + axial_position_step
                    target[0] = min(
                        self.horizontal_precontact_progress_x,
                        float(flange_position[0]) + axial_position_step,
                    )
                else:
                    target += INSERTION_AXIS * axial_position_step
            elif not self.horizontal_axial_contact_seen:
                self.horizontal_contact_search_hold_x = None
                if self.horizontal_contact_search_target_x is None:
                    self.horizontal_contact_search_target_x = max(
                        float(flange_position[0]),
                        (
                            self.horizontal_precontact_progress_x
                            if self.horizontal_precontact_progress_x is not None
                            else float(flange_position[0])
                        ),
                    )
                    self.horizontal_precontact_progress_x = None
                # Keep task progress monotonic.  The persistent reference may
                # remain ahead while the constrained mechanism temporarily
                # drifts backward; only the command sent this cycle is clipped
                # to the 0.01 mm safety window around the measured flange.
                if self.horizontal_contact_search_target_x <= (
                    float(flange_position[0])
                    + NEW_REGRASP_INSERT_CONTACT_SEARCH_MAX_LEAD
                ):
                    self.horizontal_contact_search_target_x = max(
                        self.horizontal_contact_search_target_x,
                        float(flange_position[0]),
                    ) + NEW_REGRASP_INSERT_CONTACT_SEARCH_STEP
                target[0] = min(
                    self.horizontal_contact_search_target_x,
                    float(flange_position[0])
                    + NEW_REGRASP_INSERT_CONTACT_SEARCH_MAX_LEAD,
                )
            elif self.filtered_axial_force < AXIAL_FORCE_TARGET - AXIAL_FORCE_TOLERANCE:
                self.horizontal_contact_search_target_x = None
                self.horizontal_contact_search_hold_x = None
                target += INSERTION_AXIS * AXIAL_CONTACT_MAX_DOWN_STEP
            elif self.filtered_axial_force > AXIAL_FORCE_TARGET + AXIAL_FORCE_TOLERANCE:
                target += REMOVAL_AXIS * AXIAL_ADMITTANCE_MAX_UP_STEP
        # In the final pre-contact region, alternate axial progress and Z
        # unloading.  Below the active guard X moves alone; once the guard
        # freezes X, unload Z alone before resuming axial progress.
        if z_unload_requested:
            z_unload_step = planned_z_unload_step
            target[2] += z_unload_step * float(np.sign(guide_force[2]))
        else:
            z_unload_step = 0.0
        target_orientation = quaternion_multiply(upright_delta, flange_orientation)
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=target_orientation,
            position_tolerance=(
                active_precontact_ik_tolerance
            ),
            orientation_tolerance=0.002,
        )
        if not success or action.joint_positions is None:
            self.ik_failures += 1
            self.horizontal_last_action_applied = False
            self.horizontal_last_ik_mode = "ik_failed"
            self.horizontal_last_target_dx = float("nan")
            self.horizontal_last_target_dz = float("nan")
            self.horizontal_last_raw_ik_fk_dx = float("nan")
            self.horizontal_last_clipped_ik_fk_dx = float("nan")
            self.horizontal_last_raw_joint_step_max = float("nan")
            self.horizontal_last_clipped_joint_step_max = float("nan")
            self.horizontal_last_commanded_joint_positions = None
            self.horizontal_last_commanded_joint_step = None
            if self.ik_failures > 120:
                self._fail("IK repeatedly failed during ANAFI horizontal insertion")
            return
        self.ik_failures = 0
        current = np.asarray(self.robot.get_joint_positions(), dtype=float)
        raw_joint_positions = np.asarray(action.joint_positions, dtype=float)
        raw_joint_step = raw_joint_positions - current
        clipped_joint_positions = current + np.clip(
            raw_joint_step, -0.0020, 0.0020
        )
        raw_ik_fk_dx = float("nan")
        clipped_ik_fk_dx = float("nan")
        if ARGS.trace_axial_force is not None or ARGS.trace_contact_breakdown is not None:
            # Compare the raw IK solution with the joint-limited action in
            # task space.  This is diagnostic only; both the solver output and
            # the existing +/-0.002 rad action limit remain unchanged.
            try:
                kinematics_solver = self.ik.get_kinematics_solver()
                current_fk, _ = kinematics_solver.compute_forward_kinematics(
                    END_EFFECTOR_FRAME, current, position_only=True
                )
                raw_fk, _ = kinematics_solver.compute_forward_kinematics(
                    END_EFFECTOR_FRAME, raw_joint_positions, position_only=True
                )
                clipped_fk, _ = kinematics_solver.compute_forward_kinematics(
                    END_EFFECTOR_FRAME, clipped_joint_positions, position_only=True
                )
                raw_ik_fk_dx = float(raw_fk[0] - current_fk[0])
                clipped_ik_fk_dx = float(clipped_fk[0] - current_fk[0])
            except Exception:
                # A diagnostic FK failure must not change the physical
                # controller outcome; NaN fields make the missing evidence
                # explicit in the resulting trace.
                pass
        action.joint_positions = clipped_joint_positions
        self.controller.apply_action(action)
        self.horizontal_last_action_applied = True
        self.horizontal_last_ik_mode = fine_ik_mode
        self.horizontal_last_observed_z_support = z_support_force
        self.horizontal_last_target_dx = float(target[0] - flange_position[0])
        self.horizontal_last_target_dz = float(target[2] - flange_position[2])
        self.horizontal_last_raw_ik_fk_dx = raw_ik_fk_dx
        self.horizontal_last_clipped_ik_fk_dx = clipped_ik_fk_dx
        self.horizontal_last_raw_joint_step_max = float(
            np.max(np.abs(raw_joint_step))
        )
        self.horizontal_last_clipped_joint_step_max = float(
            np.max(np.abs(clipped_joint_positions - current))
        )
        self.horizontal_last_commanded_joint_positions = (
            clipped_joint_positions.copy()
        )
        self.horizontal_last_commanded_joint_step = (
            clipped_joint_positions - current
        ).copy()
        self.horizontal_last_z_unload_step = z_unload_step
        self.horizontal_last_z_unload_latched = (
            self.horizontal_precontact_z_unload_latched
        )
        self.horizontal_last_x_hold_error = (
            float(self.horizontal_precontact_x_hold - flange_position[0])
            if self.horizontal_precontact_x_hold is not None
            else float("nan")
        )

    def _step_partial_insert_new(self) -> None:
        """Pre-engage on centerline, then establish measured lower-guide support."""
        battery_position, battery_orientation = self.new_battery.get_world_pose()
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation, 0.5 * BATTERY_YAW_MAX_STEP
        )
        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        guide_component_forces = {
            label: np.asarray(force_matrix[index + 3], dtype=float)
            for index, label in enumerate(BAY_CONTACT_LABELS)
        }
        guide_force = np.sum(list(guide_component_forces.values()), axis=0)
        axial_guide_force = abs(float(guide_force[0]))
        y_side_force = abs(float(guide_force[1]))
        z_support_force = abs(float(guide_force[2]))
        self.max_axial_bay_force = max(self.max_axial_bay_force, axial_guide_force)
        self.max_lateral_bay_force = max(self.max_lateral_bay_force, y_side_force)
        engagement = (
            battery_position[0]
            + 0.5 * BATTERY_SIZE[0]
            - BATTERY_BAY_GUIDE_ENTRY_X
        )
        axial_error = float(NEW_REGRASP_BATTERY_POSITION[0] - battery_position[0])
        centerline_error = BATTERY_BAY_POSITION[1:3] - battery_position[1:3]
        clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
            battery_position, battery_orientation
        )
        support_force_target = float(ARGS.battery_mass * 9.81)
        self.filtered_regrasp_support_force += NEW_REGRASP_SUPPORT_FILTER_ALPHA * (
            z_support_force - self.filtered_regrasp_support_force
        )
        if z_support_force >= NEW_REGRASP_SUPPORT_CONTACT_THRESHOLD:
            self.regrasp_support_contact_seen = True
        axial_target_reached = (
            abs(axial_error) <= 0.0007
            and engagement >= NEW_REGRASP_GUIDE_ENGAGEMENT - 0.001
        )
        entry_ready_for_support = (
            axial_target_reached
            and axial_guide_force <= NEW_REGRASP_AXIAL_READY_FORCE
            and angle_error <= BATTERY_YAW_TOLERANCE
            and y_side_force <= NEW_REGRASP_CONSTRAINED_SIDE_FORCE
        )
        support_established = (
            entry_ready_for_support
            and self.regrasp_support_contact_seen
            and abs(self.filtered_regrasp_support_force - support_force_target)
            <= NEW_REGRASP_SUPPORT_FORCE_TOLERANCE
            and y_side_force <= NEW_REGRASP_CONSTRAINED_SIDE_FORCE
        )

        if y_side_force > OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE:
            component_summary = ", ".join(
                f"{label}={np.round(force, 3).tolist()}N"
                for label, force in guide_component_forces.items()
            )
            self._fail(
                "Unsafe Y side load during center-grasp partial insertion: "
                f"Y={y_side_force:.2f} N, X={axial_guide_force:.2f} N, "
                f"Z_support={z_support_force:.2f} N, "
                f"sum={np.round(guide_force, 3).tolist()} N, {component_summary}"
            )
            return
        if z_support_force > OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE:
            self._fail(
                "Unsafe Z support load during center-grasp partial insertion: "
                f"Z={z_support_force:.2f} N, target={support_force_target:.2f} N"
            )
            return
        if axial_guide_force > AXIAL_FORCE_MAX_SAFE:
            component_summary = ", ".join(
                f"{label}={np.round(force, 3).tolist()}N"
                for label, force in guide_component_forces.items()
            )
            self._fail(
                "Unsafe guide-end X impact during center-grasp partial insertion: "
                f"X={axial_guide_force:.2f} N, Y={y_side_force:.2f} N, "
                f"Z_support={z_support_force:.2f} N, {component_summary}"
            )
            return
        if clearance < -GUIDE_SOLVER_PENETRATION_MAX_SAFE:
            self._fail(
                "Center-grasp guide clearance exceeded solver allowance: "
                f"minimum={clearance * 1000.0:.2f} mm, "
                f"Y={clearance_y * 1000.0:.2f} mm, Z={clearance_z * 1000.0:.2f} mm"
            )
            return
        self.stable_steps = (
            self.stable_steps + 1
            if support_established
            else 0
        )
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            phase = "support_settle" if entry_ready_for_support else "centerline_entry"
            print(
                "  center-grasp partial insertion: "
                f"phase={phase}, axial_error={axial_error * 1000.0:.2f} mm, "
                f"guide_engagement={engagement * 1000.0:.2f} mm, "
                f"guide_force=(X={axial_guide_force:.2f}, Y={y_side_force:.2f}, "
                f"Z_support_raw/filtered/target={z_support_force:.2f}/"
                f"{self.filtered_regrasp_support_force:.2f}/{support_force_target:.2f}) N, "
                f"clearance=(Y={clearance_y * 1000.0:.2f}, "
                f"Z={clearance_z * 1000.0:.2f}) mm, "
                f"angle={np.rad2deg(angle_error):.2f} deg, stable={self.stable_steps}"
            )
        if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
            print(
                "  guide support established for regrasp: "
                f"engagement={engagement * 1000.0:.2f} mm, "
                f"Z_support_raw/filtered={z_support_force:.2f}/"
                f"{self.filtered_regrasp_support_force:.2f} N"
            )
            self._advance()
            return
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        target = flange_position.copy()
        if not entry_ready_for_support:
            # Keep the pack centred and level outside/inside the mouth.  A wall
            # reaction already points away from the contacted side, so follow
            # that direction instead of continuing to chase the nominal centre.
            if y_side_force > 1.0:
                target[1] += NEW_REGRASP_CONTACT_UNLOAD_STEP * float(
                    np.sign(guide_force[1])
                )
            else:
                target[1] += float(
                    np.clip(
                        centerline_error[0],
                        -NEW_REGRASP_CENTERING_STEP,
                        NEW_REGRASP_CENTERING_STEP,
                    )
                )
            target[2] += float(
                np.clip(
                    centerline_error[1],
                    -NEW_REGRASP_CENTERING_STEP,
                    NEW_REGRASP_CENTERING_STEP,
                )
            )

            # Do not push through a guide end.  Near the mouth, reduce the
            # nominal advance by more than 4x; any measured X reaction or
            # attitude error first causes a small physical unload/correction.
            if axial_guide_force > 1.0:
                target += REMOVAL_AXIS * NEW_REGRASP_CONTACT_UNLOAD_STEP
            elif angle_error <= BATTERY_YAW_TOLERANCE:
                max_axial_step = (
                    NEW_REGRASP_ENTRY_INSERT_STEP
                    if engagement >= -NEW_REGRASP_ENTRY_SLOWDOWN_DISTANCE
                    else NEW_REGRASP_FREE_INSERT_STEP
                )
                target[0] += float(np.clip(axial_error, -max_axial_step, max_axial_step))
        else:
            # Once 40 mm engagement is established without end-face load, lock
            # X and lower gently until the bottom guide carries approximately
            # the battery weight.  Only then may the gripper open for regrasp.
            target[0] += float(
                np.clip(
                    axial_error,
                    -NEW_REGRASP_CONTACT_UNLOAD_STEP,
                    NEW_REGRASP_CONTACT_UNLOAD_STEP,
                )
            )
            target[1] += float(
                np.clip(
                    centerline_error[0],
                    -NEW_REGRASP_CENTERING_STEP,
                    NEW_REGRASP_CENTERING_STEP,
                )
            )
            support_upper_bound = (
                support_force_target + NEW_REGRASP_SUPPORT_FORCE_TOLERANCE
            )
            support_lower_bound = (
                support_force_target - NEW_REGRASP_SUPPORT_FORCE_TOLERANCE
            )
            # Raw force has priority for immediate unloading; filtering is only
            # allowed to suppress false loss-of-support decisions.  This keeps
            # low-pass phase lag from hiding a fast contact-force rise.
            if z_support_force > support_upper_bound:
                target[2] += NEW_REGRASP_CONTACT_UNLOAD_STEP
            elif (
                not self.regrasp_support_contact_seen
                or self.filtered_regrasp_support_force < support_lower_bound
            ):
                target[2] -= NEW_REGRASP_SUPPORT_STEP
            elif self.filtered_regrasp_support_force > support_upper_bound:
                target[2] += NEW_REGRASP_CONTACT_UNLOAD_STEP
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
                self._fail("IK repeatedly failed during center-grasp partial insertion")
            return
        self.ik_failures = 0
        current = self.robot.get_joint_positions()
        action.joint_positions = current + np.clip(
            action.joint_positions - current, -0.0020, 0.0020
        )
        self.controller.apply_action(action)

    def _step_align_new_regrasp(self) -> None:
        """Move open visible/physical fingers to the exposed rear grasp zone."""
        battery_position, battery_orientation = self.new_battery.get_world_pose()
        battery_rotation = quats_to_rot_matrices(battery_orientation)
        desired_tool_center = (
            battery_position + battery_rotation @ BATTERY_GRASP_POINT_OFFSET
        )
        desired_flange_orientation = quaternion_multiply(
            battery_orientation, TOOL_DOWN_ORIENTATION
        )
        desired_flange_orientation /= np.linalg.norm(desired_flange_orientation)
        desired_flange_rotation = quats_to_rot_matrices(desired_flange_orientation)
        desired_flange_position = desired_tool_center - desired_flange_rotation @ np.array(
            [0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET]
        )
        tool_center, flange_orientation, flange_rotation = self.gripper.get_tool_center()
        tool_error = desired_tool_center - tool_center
        position_error = float(np.linalg.norm(tool_error))
        relative_rotation = desired_flange_rotation.T @ flange_rotation
        relative_angle_error = float(
            np.arccos(np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0))
        )
        _, battery_angle_error = limited_upright_correction(battery_orientation, 0.0)
        engagement = (
            battery_position[0]
            + 0.5 * BATTERY_SIZE[0]
            - BATTERY_BAY_GUIDE_ENTRY_X
        )
        if engagement < NEW_REGRASP_GUIDE_ENGAGEMENT - 0.004:
            self._fail(
                "New battery lost guide support before rear regrasp: "
                f"engagement={engagement * 1000.0:.2f} mm"
            )
            return
        self.stable_steps = (
            self.stable_steps + 1
            if position_error <= 0.0007
            and relative_angle_error <= BATTERY_YAW_TOLERANCE
            else 0
        )
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            print(
                "  supported rear-regrasp alignment: "
                f"tool_error={position_error * 1000.0:.2f} mm, "
                f"tool_relative_angle={np.rad2deg(relative_angle_error):.3f} deg, "
                f"battery_angle={np.rad2deg(battery_angle_error):.3f} deg, "
                f"guide_engagement={engagement * 1000.0:.2f} mm"
            )
        if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
            self.gripper.set_collisions_enabled(True)
            print("  rear grasp zone aligned while guide carries the battery")
            self._advance()
            return
        flange_position, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
        correction = desired_flange_position - flange_position
        correction_norm = float(np.linalg.norm(correction))
        if correction_norm > 0.0010:
            correction *= 0.0010 / correction_norm
        target = flange_position + correction
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=desired_flange_orientation,
            position_tolerance=0.00005,
            orientation_tolerance=0.002,
        )
        if not success or action.joint_positions is None:
            self.ik_failures += 1
            if self.ik_failures > 120:
                self._fail("IK repeatedly failed during supported rear regrasp alignment")
            return
        self.ik_failures = 0
        current = self.robot.get_joint_positions()
        action.joint_positions = current + np.clip(
            action.joint_positions - current, -0.0020, 0.0020
        )
        self.controller.apply_action(action)

    def _step_level_new_regrasp(self) -> None:
        """Level the guide-supported pack after rear regrasp without advancing X."""
        battery_position, battery_orientation = self.new_battery.get_world_pose()
        if self.regrasp_level_hold_battery_x is None:
            self.regrasp_level_hold_battery_x = float(battery_position[0])

        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        guide_force = force_matrix[3:, :].sum(axis=0)
        axial_guide_force = abs(float(guide_force[0]))
        y_side_force = abs(float(guide_force[1]))
        z_support_force = abs(float(guide_force[2]))
        self.max_axial_bay_force = max(self.max_axial_bay_force, axial_guide_force)
        self.max_lateral_bay_force = max(self.max_lateral_bay_force, y_side_force)

        if axial_guide_force > AXIAL_FORCE_MAX_SAFE:
            self._fail(
                "Unsafe X guide load during post-regrasp leveling: "
                f"X={axial_guide_force:.2f} N"
            )
            return
        if y_side_force > OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE:
            self._fail(
                "Unsafe Y guide load during post-regrasp leveling: "
                f"Y={y_side_force:.2f} N"
            )
            return
        if z_support_force > OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE:
            self._fail(
                "Unsafe Z guide load during post-regrasp leveling: "
                f"Z={z_support_force:.2f} N"
            )
            return

        engagement = (
            battery_position[0]
            + 0.5 * BATTERY_SIZE[0]
            - BATTERY_BAY_GUIDE_ENTRY_X
        )
        if engagement < NEW_REGRASP_GUIDE_ENGAGEMENT - 0.004:
            self._fail(
                "New battery lost guide support during post-regrasp leveling: "
                f"engagement={engagement * 1000.0:.2f} mm"
            )
            return

        clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
            battery_position, battery_orientation
        )
        x_error = float(self.regrasp_level_hold_battery_x - battery_position[0])
        yz_error = BATTERY_BAY_POSITION[1:3] - battery_position[1:3]
        yz_error_norm = float(np.linalg.norm(yz_error))
        upright_delta, angle_error = limited_upright_correction(
            battery_orientation, NEW_REGRASP_LEVEL_ANGLE_STEP
        )
        level_established = (
            abs(x_error) <= 0.001
            and np.all(
                np.abs(yz_error) <= NEW_REGRASP_LEVEL_CENTER_TOLERANCE
            )
            and angle_error <= BATTERY_YAW_TOLERANCE
            and clearance >= -GUIDE_SOLVER_PENETRATION_MAX_SAFE
            and y_side_force <= NEW_REGRASP_CONSTRAINED_SIDE_FORCE
            and z_support_force <= NEW_REGRASP_LEVEL_SUPPORT_FORCE_MAX
        )
        self.stable_steps = self.stable_steps + 1 if level_established else 0
        if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
            print(
                "  post-regrasp constrained leveling: "
                f"angle={np.rad2deg(angle_error):.3f} deg, "
                f"x_hold_error={x_error * 1000.0:.2f} mm, "
                f"YZ_error={yz_error_norm * 1000.0:.2f} mm, "
                f"clearance=(min={clearance * 1000.0:.2f}, "
                f"Y={clearance_y * 1000.0:.2f}, Z={clearance_z * 1000.0:.2f}) mm, "
                f"guide_force=(X={axial_guide_force:.2f}, Y={y_side_force:.2f}, "
                f"Z={z_support_force:.2f}) N, stable={self.stable_steps}"
            )
        if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
            print(
                "  post-regrasp leveling complete before axial insertion: "
                f"angle={np.rad2deg(angle_error):.3f} deg, "
                f"YZ_error={yz_error_norm * 1000.0:.2f} mm, "
                f"Z_support={z_support_force:.2f} N, "
                f"clearance={clearance * 1000.0:.2f} mm"
            )
            self._advance()
            return

        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        target = flange_position.copy()
        support_upper_bound = (
            float(ARGS.battery_mass * 9.81) + NEW_REGRASP_SUPPORT_FORCE_TOLERANCE
        )
        # Treat constrained guide reactions per axis.  A vertical support load
        # must not disable the independent X hold or the attitude correction.
        axial_unloading = axial_guide_force > NEW_REGRASP_AXIAL_READY_FORCE
        lateral_unloading = y_side_force > NEW_REGRASP_CONSTRAINED_SIDE_FORCE
        vertical_unloading = z_support_force > support_upper_bound
        if axial_guide_force > NEW_REGRASP_AXIAL_READY_FORCE:
            target[0] += NEW_REGRASP_LEVEL_POSITION_STEP * float(np.sign(guide_force[0]))
        else:
            x_hold_step = (
                NEW_REGRASP_LEVEL_X_RECOVERY_STEP
                if abs(x_error) > 0.001
                else NEW_REGRASP_LEVEL_POSITION_STEP
            )
            target[0] += float(
                np.clip(
                    x_error,
                    -x_hold_step,
                    x_hold_step,
                )
            )
        if lateral_unloading:
            target[1] += NEW_REGRASP_LEVEL_POSITION_STEP * float(np.sign(guide_force[1]))
        else:
            target[1] += float(
                np.clip(
                    yz_error[0],
                    -NEW_REGRASP_LEVEL_POSITION_STEP,
                    NEW_REGRASP_LEVEL_POSITION_STEP,
                )
            )
        if vertical_unloading:
            target[2] += NEW_REGRASP_CONTACT_UNLOAD_STEP * float(np.sign(guide_force[2]))
        else:
            target[2] += float(
                np.clip(
                    yz_error[1],
                    -NEW_REGRASP_LEVEL_POSITION_STEP,
                    NEW_REGRASP_LEVEL_POSITION_STEP,
                )
            )
        # Preserve two newtons of headroom below the independent hard stop.
        # Position holding/unloading continues while only rotation is paused.
        attitude_blocked = (
            axial_unloading
            or lateral_unloading
            or z_support_force >= NEW_REGRASP_LEVEL_ATTITUDE_Z_GUARD
        )
        target_orientation = (
            flange_orientation
            if attitude_blocked
            else quaternion_multiply(upright_delta, flange_orientation)
        )
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=target_orientation,
            position_tolerance=0.00005,
            orientation_tolerance=0.002,
        )
        if not success or action.joint_positions is None:
            self.ik_failures += 1
            if self.ik_failures > 120:
                self._fail("IK repeatedly failed during post-regrasp constrained leveling")
            return
        self.ik_failures = 0
        current = self.robot.get_joint_positions()
        action.joint_positions = current + np.clip(
            action.joint_positions - current, -0.0010, 0.0010
        )
        self.controller.apply_action(action)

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
        self._check_carrier_contacts()
        if self.failed:
            return
        if self.state in {"extract_old", "lift_old", "transfer_old", "correct_old_recycle", "descend_recycle"}:
            self._update_grasp_slip(self.old_battery)
            if self.failed:
                return
        if self.state in {
            "lift_new",
            "transfer_new",
            "pre_entry_align_new",
            "partial_insert_new",
            "level_new_regrasp",
            "force_insert_new",
        }:
            self._update_grasp_slip(self.new_battery)
            if self.failed:
                return
        if self.state == "pre_entry_align_new":
            self._step_horizontal_pre_entry()
            return
        if self.state == "partial_insert_new":
            self._step_partial_insert_new()
            return
        if self.state == "open_new_for_regrasp":
            self.gripper.open_step(max_delta=0.00020)
            if (
                self.gripper.collisions_enabled
                and self.gripper.aperture >= GRIPPER_FAST_APERTURE
            ):
                self.new_battery.set_linear_velocity(np.zeros(3))
                self.new_battery.set_angular_velocity(np.zeros(3))
                self.gripper.set_collisions_enabled(False)
                print(
                    "  guide-supported center grasp released; "
                    f"clear aperture={self.gripper.aperture * 1000.0:.1f} mm"
                )
            if self.gripper.is_width_reached():
                self._advance()
            return
        if self.state == "align_new_regrasp":
            self._step_align_new_regrasp()
            return
        if self.state == "level_new_regrasp":
            self._step_level_new_regrasp()
            return
        if self.state == "force_insert_new":
            self._step_horizontal_force_insert()
            return

        if self.state in {"align_old", "align_new"}:
            self.gripper.set_collisions_enabled(False)
            self.gripper.open_step()
            if self.steps_in_state >= GRIPPER_ALIGN_STEPS:
                battery = self._active_battery()
                battery_position, battery_orientation = battery.get_world_pose()
                pregrasp_error = float(np.linalg.norm(battery_position[:2] - self._pick_position()[:2]))
                if pregrasp_error > 0.005:
                    self._fail(f"Pre-grasp centering failed: battery shifted {pregrasp_error * 1000.0:.2f} mm")
                    return
                self.gripper.set_collisions_enabled(True)
                print(f"  pre-grasp battery centering error={pregrasp_error * 1000.0:.2f} mm")
                self._advance()
            return

        if self.state in {"close_old", "close_new", "close_new_regrasp"}:
            battery = self._active_battery()
            if self.steps_in_state == 1:
                self.gripper.print_fingertip_diagnostics("before close", battery)
            self.gripper.close_step()
            if self.steps_in_state >= GRIPPER_COMMAND_STEPS:
                self.gripper.print_fingertip_diagnostics("after close", battery)
                print(
                    f"  gripper target/measured aperture="
                    f"{self.gripper.aperture * 1000.0:.1f}/"
                    f"{self.gripper.measured_aperture * 1000.0:.1f} mm"
                )
                battery_position, battery_orientation = battery.get_world_pose()
                tool_center, _, _ = self.gripper.get_tool_center()
                self.grasp_offset = battery_position - tool_center
                flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
                self.grasp_flange_position = flange_position.copy()
                self.grasp_flange_orientation = flange_orientation.copy()
                self._reset_grasp_slip_reference(battery)
                contact = self._finger_contact_metrics(battery)
                print(
                    "  friction grasp contact: "
                    f"normal_left/right={contact['left_normal_n']:.2f}/"
                    f"{contact['right_normal_n']:.2f} N, "
                    f"tangential={contact['tangential_n']:.2f} N, "
                    f"capacity={contact['friction_capacity_n']:.2f} N, "
                    f"utilization={contact['friction_utilization']:.2f}, "
                    f"design_required_per_pad={contact['required_per_pad_n']:.2f} N"
                )
                print(
                    "  grasp pitch balance: "
                    f"capacity={contact['pitch_moment_capacity_nm']:.3f} N*m, "
                    f"design_required={contact['required_pitch_moment_nm']:.3f} N*m, "
                    f"required_total_normal={contact['required_total_normal_for_pitch_n']:.1f} N"
                )
                if (
                    self.state != "close_new_regrasp"
                    and contact["pitch_moment_capacity_nm"]
                    < contact["required_pitch_moment_nm"]
                ):
                    self._fail(
                        "Rear grasp does not meet pitch-moment design capacity: "
                        f"capacity={contact['pitch_moment_capacity_nm']:.3f} N*m, "
                        f"required={contact['required_pitch_moment_nm']:.3f} N*m"
                    )
                    return
                if self.state == "close_new_regrasp" and min(
                    contact["left_normal_n"], contact["right_normal_n"]
                ) < contact["required_per_pad_n"]:
                    self._fail(
                        "Guide-supported rear regrasp lacks translational friction capacity: "
                        f"normal_left/right={contact['left_normal_n']:.2f}/"
                        f"{contact['right_normal_n']:.2f} N, "
                        f"required_per_pad={contact['required_per_pad_n']:.2f} N"
                    )
                    return
                grasp_point_offset = self._expected_grasp_point_offset()
                battery_rotation = quats_to_rot_matrices(battery_orientation)
                expected_offset = -(battery_rotation @ grasp_point_offset)
                grasp_residual = self.grasp_offset - expected_offset
                grasp_error = float(np.linalg.norm(grasp_residual))
                if grasp_error > 0.015:
                    self._fail(f"Grasp-zone error is {grasp_error * 1000.0:.2f} mm")
                    return
                if not self.gripper.is_grasping_battery(battery, grasp_point_offset):
                    self._fail("Robotiq proxy did not report a valid battery grasp after closing")
                    return
                compensation = grasp_residual.copy()
                compensation[2] = 0.0
                if self.state == "close_old":
                    self.targets["transfer_old"] -= compensation
                    self.targets["descend_recycle"] -= compensation
                elif self.state == "close_new":
                    self.targets["transfer_new"] -= compensation
                    self.targets["descend_bay"] -= compensation
                print(
                    f"  measured grasp offset={np.round(self.grasp_offset * 1000.0, 2)} mm; "
                    "placement target compensated"
                )
                self._advance()
            return

        if self.state == "release_latch":
            # The official CAD exposes a release button but not its internal
            # spring/clip mechanics.  This actuator is therefore a visible
            # kinematic interface event, not a claimed latch-force model.
            phase = min(1.0, self.steps_in_state / 90.0)
            actuator_position = (
                LATCH_ACTUATOR_RETRACTED
                + phase * (LATCH_ACTUATOR_PRESSED - LATCH_ACTUATOR_RETRACTED)
            )
            latch_prim = get_current_stage().GetPrimAtPath(LATCH_ACTUATOR_PATH)
            UsdGeom.XformCommonAPI(latch_prim).SetTranslate(
                Gf.Vec3d(*[float(value) for value in actuator_position])
            )
            if self.steps_in_state >= 90:
                print("  ANAFI battery release button pressed; horizontal extraction enabled")
                self._advance()
            return

        if self.state in {"open_old", "open_new"}:
            if self.steps_in_state == 1:
                if self.state == "open_old":
                    # While the fingers constrain the pack, PhysX can report a
                    # non-zero solver velocity even when the 30-frame world-pose
                    # window proves that the pack is stationary.  If that
                    # latent value is retained when the proxy contacts are
                    # removed it becomes a fictitious release impulse.  Match
                    # the rigid-body state to the measured stationary state in
                    # the same step as release; gravity and tray friction then
                    # govern the free pack normally.
                    self.old_battery.set_linear_velocity(np.zeros(3))
                    self.old_battery.set_angular_velocity(np.zeros(3))
                    print(
                        "  recycle release velocity synchronized to measured "
                        "stationary pose"
                    )
                # The hidden cuboids represent only the compliant contact pads,
                # not the real finger links' outward retraction path.  Disable
                # those proxy collisions after support has been transferred to
                # the recycle table or battery seat, otherwise their simplified
                # boxes can sweep through and launch an already released pack.
                # Friction/contact remains active throughout both grasps and all
                # carried motion; only the post-placement opening is excluded.
                if self.state == "open_new":
                    self.gripper.set_collisions_enabled(False)
            if self.state == "open_old" and self.gripper.collisions_enabled:
                # Unload the old pack through a real gradual finger motion.
                # At 0.20 mm aperture change per 60 Hz step this is 12 mm/s,
                # below the declared 20 mm/s Robotiq command.  Remove the
                # simplified pad colliders only after a 60 mm clear aperture,
                # when they no longer touch the 50 mm-wide pack.
                self.gripper.open_step(max_delta=0.00020)
                if self.gripper.aperture >= GRIPPER_FAST_APERTURE:
                    self.old_battery.set_linear_velocity(np.zeros(3))
                    self.old_battery.set_angular_velocity(np.zeros(3))
                    self.gripper.set_collisions_enabled(False)
                    print(
                        "  recycle grasp unloaded through physical opening; "
                        f"clear aperture={self.gripper.aperture * 1000.0:.1f} mm"
                    )
            else:
                self.gripper.open_step()
            if self.gripper.is_width_reached():
                self._advance()
            return

        if self.state == "extract_old":
            battery_position, battery_orientation = self.old_battery.get_world_pose()
            force_matrix = np.asarray(
                self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
            ).reshape(-1, 3)
            guide_force = force_matrix[3:, :].sum(axis=0)
            # For a horizontal cassette the lower Z guide legitimately carries
            # gravity.  Only Y is a harmful side load during extraction; using
            # the Z support reaction as a lateral error made the wrist climb
            # away from an otherwise secure friction grasp.
            lateral_force = abs(float(guide_force[1]))
            support_force = abs(float(guide_force[2]))
            self.max_old_extraction_lateral_force = max(
                self.max_old_extraction_lateral_force, lateral_force
            )
            self.lateral_contact_steps = (
                self.lateral_contact_steps + 1
                if lateral_force > OLD_EXTRACTION_LATERAL_FORCE_MAX_SAFE
                else 0
            )
            if self.lateral_contact_steps >= 3:
                self._fail(f"Unsafe sustained side contact during old-battery extraction: {lateral_force:.2f} N")
                return

            side_center_error = abs(float(battery_position[1] - BATTERY_BAY_POSITION[1]))
            support_drop = max(0.0, float(BATTERY_BAY_POSITION[2] - battery_position[2]))
            self.max_old_extraction_support_drop = max(
                self.max_old_extraction_support_drop, support_drop
            )
            battery_front_x = battery_position[0] + BATTERY_SIZE[0] / 2.0
            still_in_guide = battery_front_x >= BATTERY_BAY_GUIDE_ENTRY_X
            if still_in_guide and side_center_error > OLD_EXTRACTION_MAX_CENTER_ERROR:
                self._fail(
                    "Old battery exceeded Y centerline tolerance during guided extraction: "
                    f"side={side_center_error * 1000.0:.2f} mm, "
                    f"supported_z_drop={support_drop * 1000.0:.2f} mm"
                )
                return
            if still_in_guide:
                clearance, clearance_y, clearance_z = battery_bay_clearance_yz(
                    battery_position, battery_orientation
                )
                self.min_old_extraction_clearance = min(
                    self.min_old_extraction_clearance, clearance
                )
            if battery_position[0] <= EXTRACTED_BATTERY_POSITION[0] + 0.002:
                print(
                    f"  horizontal extraction clear; lateral peak="
                    f"{self.max_old_extraction_lateral_force:.2f} N, "
                    f"min clearance={self.min_old_extraction_clearance * 1000.0:.2f} mm, "
                    f"max supported Z drop={self.max_old_extraction_support_drop * 1000.0:.2f} mm, "
                    f"rear stroke={(BATTERY_BAY_POSITION[0] - battery_position[0]) * 1000.0:.1f} mm"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            target = flange_position.copy()
            if self.grasp_flange_position is not None:
                # Use one absolute world-height reference captured at grasp
                # closure.  Basing every target on the latest measured pose
                # inherited the small IK residual on every iteration and made
                # the fingers descend faster than the rail-supported battery.
                target[2] = self.grasp_flange_position[2]
            if lateral_force > 1.0:
                target[1] += 0.00015 * float(np.sign(guide_force[1]))
            else:
                y_error = float(BATTERY_BAY_POSITION[1] - battery_position[1])
                target[1] += float(np.clip(y_error, -0.00012, 0.00012))
            # Keep the grasp height fixed while the lower rail supports the
            # horizontal pack.  Vertical lift begins only after the pack has
            # cleared the guide in the dedicated lift_old state.
            target += REMOVAL_AXIS * 0.00030
            if self.steps_in_state % 60 == 0:
                print(
                    f"  horizontal extraction: side_y={lateral_force:.2f} N, "
                    f"support_z={support_force:.2f} N, "
                    f"battery x={battery_position[0]:.5f} m"
                )
            # The guide walls already constrain pack orientation.  Lock the
            # wrist to the measured attitude at grasp closure: this avoids both
            # accumulating measured-pose drift and a discontinuous jump to a
            # nominal quaternion when the IK stopped within its tolerance.
            target_orientation = (
                self.grasp_flange_orientation
                if self.grasp_flange_orientation is not None
                else flange_orientation
            )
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
            action.joint_positions = current + np.clip(
                action.joint_positions - current, -0.0020, 0.0020
            )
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
                    f"upright angle={np.rad2deg(angle_error):.2f} deg, "
                    f"yaw error={np.rad2deg(abs(quaternion_yaw(battery_orientation))):.2f} deg, "
                    f"z={battery_position[2]:.5f} m"
                )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    f"  old battery recycle alignment: xy={xy_error * 1000.0:.2f} mm, "
                    f"upright angle={np.rad2deg(angle_error):.2f} deg, "
                    f"yaw error={np.rad2deg(abs(quaternion_yaw(battery_orientation))):.2f} deg"
                )
                _, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
                self.grasp_flange_orientation = flange_orientation.copy()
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

        if self.state == "descend_recycle":
            battery_position, _ = self.old_battery.get_world_pose()
            battery_bottom = float(battery_position[2] - BATTERY_CENTER_Z)
            recycle_hover_clearance = RECYCLE_RELEASE_CLEARANCE
            recycle_bottom_clearance = battery_bottom - RECYCLE_TRAY_TOP_Z
            recycle_xy_error_vector = RECYCLE_POSITION[:2] - battery_position[:2]
            recycle_xy_error = float(np.linalg.norm(recycle_xy_error_vector))
            recycle_xy_correction = recycle_xy_error_vector.copy()
            if recycle_xy_error > RECYCLE_DESCENT_XY_MAX_STEP:
                recycle_xy_correction *= (
                    RECYCLE_DESCENT_XY_MAX_STEP / recycle_xy_error
                )
            support_engaged = (
                recycle_bottom_clearance
                <= recycle_hover_clearance + 0.0005
            )
            recycle_settle_xy_tolerance = (
                RECYCLE_SUPPORTED_XY_SETTLE_TOLERANCE
                if support_engaged
                else BATTERY_CLOSED_LOOP_TOLERANCE
            )
            ready_to_settle = (
                recycle_bottom_clearance <= recycle_hover_clearance
                and recycle_xy_error <= recycle_settle_xy_tolerance
            )
            if ready_to_settle:
                battery_linear_velocity = np.asarray(
                    self.old_battery.get_linear_velocity(), dtype=float
                )
                battery_linear_speed = float(np.linalg.norm(battery_linear_velocity))
                battery_horizontal_speed = float(
                    np.linalg.norm(battery_linear_velocity[:2])
                )
                self.recycle_position_history.append(battery_position.copy())
                if (
                    len(self.recycle_position_history)
                    > RECYCLE_RELEASE_WINDOW_STEPS + 1
                ):
                    self.recycle_position_history.pop(0)
                if (
                    len(self.recycle_position_history)
                    < RECYCLE_RELEASE_WINDOW_STEPS + 1
                ):
                    measured_horizontal_speed = float("inf")
                else:
                    measured_horizontal_speed = float(
                        np.linalg.norm(
                            self.recycle_position_history[-1][:2]
                            - self.recycle_position_history[0][:2]
                        )
                        / (RECYCLE_RELEASE_WINDOW_STEPS * AXIAL_ADMITTANCE_DT)
                    )
                self.last_recycle_battery_position = battery_position.copy()
                flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
                if self.recycle_hold_position is None:
                    self.recycle_hold_position = flange_position.copy()
                    self.recycle_hold_orientation = flange_orientation.copy()
                self.stable_steps = (
                    self.stable_steps + 1
                    if measured_horizontal_speed <= RECYCLE_RELEASE_MAX_LINEAR_SPEED
                    else 0
                )
                if self.steps_in_state % 30 == 0 or self.stable_steps == 1:
                    print(
                        "  recycle release settling: "
                        "bottom clearance="
                        f"{recycle_bottom_clearance * 1000.0:.2f} mm, "
                        f"xy error={recycle_xy_error * 1000.0:.2f} mm, "
                        f"velocity={np.round(battery_linear_velocity * 1000.0, 2)} mm/s, "
                        f"solver horizontal speed={battery_horizontal_speed * 1000.0:.2f} mm/s, "
                        "measured horizontal speed="
                        f"{measured_horizontal_speed * 1000.0:.2f} mm/s, "
                        f"stable={self.stable_steps}/{RECYCLE_RELEASE_STABLE_STEPS}"
                    )
                if self.stable_steps >= RECYCLE_RELEASE_STABLE_STEPS:
                    print(
                        "  recycle hover settled; "
                        "measured horizontal speed="
                        f"{measured_horizontal_speed * 1000.0:.2f} mm/s, "
                        f"solver horizontal speed={battery_horizontal_speed * 1000.0:.2f} mm/s, "
                        f"total speed={battery_linear_speed * 1000.0:.2f} mm/s"
                    )
                    self._advance()
                    return
                action, success = self.ik.compute_inverse_kinematics(
                    target_position=self.recycle_hold_position,
                    target_orientation=self.recycle_hold_orientation,
                    position_tolerance=0.00005,
                    orientation_tolerance=0.002,
                )
                if not success or action.joint_positions is None:
                    self.ik_failures += 1
                    if self.ik_failures > 120:
                        self._fail("IK repeatedly failed while settling above recycle tray")
                    return
                self.ik_failures = 0
                current = self.robot.get_joint_positions()
                action.joint_positions = current + np.clip(
                    action.joint_positions - current, -0.0010, 0.0010
                )
                self.controller.apply_action(action)
                return
            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            if self.recycle_descent_reference_position is None:
                # Calibrate a fixed absolute XY reference from the measured
                # battery center at state entry.  Do not integrate from the
                # latest flange pose: small tracking errors would otherwise
                # become the next command and accumulate over the long stroke.
                self.recycle_descent_reference_position = flange_position.copy()
                self.recycle_descent_reference_position[:2] += (
                    RECYCLE_POSITION[:2] - battery_position[:2]
                )
            target = flange_position.copy()
            target[:2] = (
                self.recycle_descent_reference_position[:2]
                + recycle_xy_correction
            )
            if recycle_bottom_clearance > recycle_hover_clearance:
                recycle_down_step = (
                    0.00010 if recycle_bottom_clearance <= 0.005 else 0.00035
                )
                target[2] -= min(
                    recycle_down_step,
                    recycle_bottom_clearance - recycle_hover_clearance,
                )
            if self.steps_in_state % 120 == 0:
                print(
                    "  recycle closed-loop descent: "
                    f"xy error={recycle_xy_error * 1000.0:.2f} mm, "
                    f"bottom clearance={recycle_bottom_clearance * 1000.0:.2f} mm"
                )
            target_orientation = (
                self.grasp_flange_orientation
                if self.grasp_flange_orientation is not None
                else flange_orientation
            )
            action, success = self.ik.compute_inverse_kinematics(
                target_position=target,
                target_orientation=target_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.002,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("IK repeatedly failed during controlled recycle descent")
                return
            self.ik_failures = 0
            current = self.robot.get_joint_positions()
            action.joint_positions = current + np.clip(
                action.joint_positions - current, -0.0015, 0.0015
            )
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
                >= BAY_GUIDE_TOP_Z + PRE_INSERTION_MIN_BOTTOM_CLEARANCE
                else 0
            )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    "  pre-insertion battery closed-loop error="
                    f"{battery_xy_error * 1000.0:.2f} mm; "
                    f"3D angle={np.rad2deg(battery_angle_error):.2f} deg; "
                    f"yaw={np.rad2deg(battery_yaw):.2f} deg; "
                    f"bottom clearance above guide="
                    f"{(battery_position[2] - BATTERY_CENTER_Z - BAY_GUIDE_TOP_Z) * 1000.0:.2f} mm; "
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
                + BAY_GUIDE_TOP_Z
                + ENTRY_HOVER_BOTTOM_CLEARANCE
            )
            battery_error = target_battery_center - battery_position
            battery_xy_error = float(np.linalg.norm(battery_error[:2]))
            battery_z_error = float(battery_error[2])
            upright_delta, battery_angle_error = limited_upright_correction(
                battery_orientation, BATTERY_YAW_MAX_STEP
            )
            battery_bottom = battery_position[2] - BATTERY_CENTER_Z
            bottom_clearance = battery_bottom - BAY_GUIDE_TOP_Z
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
            if battery_bottom <= BAY_GUIDE_TOP_Z:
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
            if self.last_insert_battery_z is None:
                self.current_insert_battery_vz = 0.0
            else:
                raw_insert_battery_vz = (
                    float(battery_position[2]) - self.last_insert_battery_z
                ) / AXIAL_ADMITTANCE_DT
                self.current_insert_battery_vz += (
                    AXIAL_PRECONTACT_VELOCITY_FILTER_ALPHA
                    * (raw_insert_battery_vz - self.current_insert_battery_vz)
                )
            self.last_insert_battery_z = float(battery_position[2])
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
            if battery_bottom <= BAY_GUIDE_TOP_Z + 0.001:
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
                or battery_bottom <= BAY_GUIDE_TOP_Z + 0.006
                or battery_position[2] <= BATTERY_BAY_POSITION[2] + 0.003
            )
            if raw_axial_force > AXIAL_FIRST_CONTACT_THRESHOLD and not self.axial_first_contact_seen:
                self.axial_first_contact_seen = True
                self.axial_first_contact_steps = 0
                # The free-space admittance is normally saturated downward at
                # first contact.  Clear that stored velocity immediately so it
                # cannot re-command penetration after the short braking phase.
                self.axial_admittance_velocity = 0.0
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
                xy_step = 0.00080 if battery_bottom > BAY_GUIDE_TOP_Z else 0.00025
                if error_norm > xy_step:
                    battery_error *= xy_step / error_norm
                correction_target[:2] += battery_error
                in_precontact_approach = (
                    not self.axial_first_contact_seen
                    and battery_bottom <= AXIAL_PRECONTACT_BOTTOM_HEIGHT
                )
                in_contact_reapproach = (
                    self.axial_first_contact_seen
                    and raw_axial_force <= AXIAL_FIRST_CONTACT_THRESHOLD
                    and self.filtered_axial_force <= AXIAL_FIRST_CONTACT_THRESHOLD
                )
                in_first_contact_transition = (
                    self.axial_first_contact_seen
                    and self.axial_first_contact_steps <= AXIAL_FIRST_CONTACT_TRANSITION_STEPS
                )
                onset_impact = (
                    self.filtered_axial_force < AXIAL_CONTACT_ONSET_FILTER_RELEASE
                    and raw_axial_force > AXIAL_CONTACT_ONSET_UNLOAD_THRESHOLD
                )
                if (
                    raw_axial_force > AXIAL_FIRST_CONTACT_UNLOAD_THRESHOLD
                    or onset_impact
                ):
                    # Raw force reacts one filter window earlier than the
                    # admittance signal.  Keep this emergency unloading branch
                    # active for every re-contact, not only the first ten
                    # transition frames.
                    self.axial_admittance_velocity = 0.0
                    unload_reference = (
                        self.axial_precontact_target_z
                        if self.axial_precontact_target_z is not None
                        else flange_position[2]
                    )
                    self.axial_precontact_target_z = (
                        unload_reference + AXIAL_FIRST_CONTACT_UP_STEP
                    )
                    self.axial_precontact_stable_steps = 0
                    correction_target[2] = self.axial_precontact_target_z
                elif in_precontact_approach or in_contact_reapproach:
                    # Do not wait for a force sample before arresting the long
                    # deep-bay descent.  The physical joint controller can lag
                    # the per-frame flange target, so use measured battery
                    # velocity in the final 2.5 mm and approach the seat only
                    # after that residual velocity has been removed.
                    self.axial_admittance_velocity = 0.0
                    if self.axial_precontact_target_z is None:
                        self.axial_precontact_target_z = float(flange_position[2])
                        self.axial_precontact_stable_steps = 0
                    velocity_settled = (
                        abs(self.current_insert_battery_vz)
                        <= abs(AXIAL_PRECONTACT_MAX_DESCENT_VELOCITY)
                    )
                    self.axial_precontact_stable_steps = (
                        self.axial_precontact_stable_steps + 1
                        if velocity_settled
                        else 0
                    )
                    if (
                        self.axial_precontact_stable_steps
                        >= AXIAL_PRECONTACT_SETTLE_STEPS
                    ):
                        self.axial_precontact_target_z -= AXIAL_PRECONTACT_DOWN_STEP
                    correction_target[2] = self.axial_precontact_target_z
                elif in_first_contact_transition:
                    # Command enough upward travel to overcome the measured
                    # joint/controller lag while the battery is still moving
                    # downward.  A 0.04 mm command was smaller than the observed
                    # ~0.05 mm/frame lag and therefore allowed force to build
                    # even though the nominal target was unloading.  The normal
                    # 30 N hard stop remains unchanged.
                    if (
                        self.current_insert_battery_vz
                        < AXIAL_FIRST_CONTACT_DESCENT_VELOCITY
                    ):
                        transition_reference = (
                            self.axial_precontact_target_z
                            if self.axial_precontact_target_z is not None
                            else flange_position[2]
                        )
                        self.axial_precontact_target_z = (
                            transition_reference + AXIAL_FIRST_CONTACT_UP_STEP
                        )
                        correction_target[2] = self.axial_precontact_target_z
                    elif self.axial_precontact_target_z is not None:
                        correction_target[2] = self.axial_precontact_target_z
                    # Otherwise hold Z during the short first-contact transition.
                else:
                    self.axial_precontact_target_z = None
                    self.axial_precontact_stable_steps = 0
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
        held_motion_states = {
            "lift_old",
            "transfer_old",
            "descend_recycle",
            "lift_new",
            "transfer_new",
            "descend_bay",
        }
        target_orientation = (
            self.grasp_flange_orientation
            if self.state in held_motion_states and self.grasp_flange_orientation is not None
            else TOOL_DOWN_ORIENTATION
        )
        action, success = self.ik.compute_inverse_kinematics(
            target_position=target,
            target_orientation=target_orientation,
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
        if self.state in {"transfer_old", "transfer_new"}:
            joint_step_limit = 0.0025
        else:
            joint_step_limit = 0.0015 if self.state in held_motion_states else 0.012
        action.joint_positions = current_joints + np.clip(
            action.joint_positions - current_joints, -joint_step_limit, joint_step_limit
        )
        self.controller.apply_action(action)

        current_position, _ = self.ik.compute_end_effector_pose(position_only=True)
        error = float(np.linalg.norm(current_position - target))
        motion_tolerance = 0.012 if self.state in held_motion_states else POSITION_TOLERANCE
        self.stable_steps = self.stable_steps + 1 if error <= motion_tolerance else 0
        if self.steps_in_state % 300 == 0:
            print(
                f"  {self.state} motion progress: flange_error={error * 1000.0:.2f} mm, "
                f"tolerance={motion_tolerance * 1000.0:.1f} mm"
            )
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
    RigidContactView,
    RigidContactView,
    RigidContactView,
]:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")
    validate_static_workcell_layout()
    old_initial_position = BATTERY_BAY_POSITION + xy_perturbation_mm(ARGS.old_battery_xy_mm)
    new_initial_position = NEW_BATTERY_POSITION + xy_perturbation_mm(ARGS.new_battery_xy_mm)
    old_initial_orientation = yaw_orientation(ARGS.old_battery_yaw_deg)
    new_initial_orientation = yaw_orientation(ARGS.new_battery_yaw_deg)

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    add_demo_lighting()
    base_contact_material = PhysicsMaterial(
        prim_path="/World/BatteryBayCompliantBaseMaterial",
        name="battery_bay_compliant_base_material",
        static_friction=2.0 * ARGS.friction_scale,
        dynamic_friction=1.5 * ARGS.friction_scale,
        restitution=0.0,
    )
    base_material_prim = get_current_stage().GetPrimAtPath(
        "/World/BatteryBayCompliantBaseMaterial"
    )
    base_material_api = PhysxSchema.PhysxMaterialAPI.Apply(base_material_prim)
    base_material_api.CreateCompliantContactStiffnessAttr().Set(
        BAY_BASE_CONTACT_STIFFNESS
    )
    base_material_api.CreateCompliantContactDampingAttr().Set(
        BAY_BASE_CONTACT_DAMPING
    )
    base_material_api.CreateCompliantContactAccelerationSpringAttr().Set(False)
    carrier_collision_paths = add_anafi_horizontal_guides(world, base_contact_material)
    set_battery_bay_collisions(True)
    high_friction_material = PhysicsMaterial(
        prim_path="/World/HighFrictionMaterial",
        name="high_friction_material",
        static_friction=2.0 * ARGS.friction_scale,
        dynamic_friction=1.5 * ARGS.friction_scale,
        restitution=0.0,
    )
    battery_shell_material = PhysicsMaterial(
        prim_path="/World/BatteryShellMaterial",
        name="battery_shell_material",
        static_friction=BATTERY_SHELL_STATIC_FRICTION * ARGS.friction_scale,
        dynamic_friction=BATTERY_SHELL_DYNAMIC_FRICTION * ARGS.friction_scale,
        restitution=0.0,
    )
    fingertip_rubber_material = PhysicsMaterial(
        prim_path="/World/FingertipRubberMaterial",
        name="fingertip_rubber_material",
        static_friction=ROBOTIQ_PAD_STATIC_FRICTION * ARGS.friction_scale,
        dynamic_friction=ROBOTIQ_PAD_DYNAMIC_FRICTION * ARGS.friction_scale,
        restitution=0.0,
    )
    for material_path in ("/World/BatteryShellMaterial", "/World/FingertipRubberMaterial"):
        material_prim = get_current_stage().GetPrimAtPath(material_path)
        PhysxSchema.PhysxMaterialAPI.Apply(material_prim).CreateFrictionCombineModeAttr().Set("min")

    robot_asset = assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd"
    add_reference_to_stage(robot_asset, ROBOT_PRIM_PATH)
    configure_rizon_flange_explicit_inertia()
    # The imported Robotiq 2F-85 USD supplies the visible linkage.  The two
    # simple dynamic cuboids below represent physically realizable replaceable
    # rubber pads: their contact planes follow the visible pads, and their
    # material and clamp-force limits are explicit calibration parameters.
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
            color=np.array([0.13, 0.16, 0.18]),
            mass=ARGS.battery_mass,
            physics_material=battery_shell_material,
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
            color=np.array([0.13, 0.16, 0.18]),
            mass=ARGS.battery_mass,
            physics_material=battery_shell_material,
        )
    )
    add_official_anafi_battery_visual("/World/OldBattery")
    add_official_anafi_battery_visual("/World/NewBattery")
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
    world.scene.add(FixedCuboid(
        prim_path="/World/RecycleTray",
        name="recycle_tray",
        position=np.array(
            [RECYCLE_POSITION[0], RECYCLE_POSITION[1], 0.5 * RECYCLE_TRAY_TOP_Z]
        ),
        size=1.0,
        scale=RECYCLE_TRAY_SIZE,
        color=np.array([0.1, 0.8, 0.2]),
        physics_material=high_friction_material,
    ))
    world.scene.add(FixedCuboid(
        prim_path="/World/NewBatteryStand",
        name="new_battery_stand",
        position=np.array(
            [
                NEW_BATTERY_POSITION[0],
                NEW_BATTERY_POSITION[1],
                0.5 * NEW_BATTERY_STAND_TOP_Z,
            ]
        ),
        size=1.0,
        scale=NEW_BATTERY_STAND_SIZE,
        color=np.array([0.12, 0.32, 0.72]),
        physics_material=high_friction_material,
    ))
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
            physics_material=fingertip_rubber_material,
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
            physics_material=fingertip_rubber_material,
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
    palm_mass_api = UsdPhysics.MassAPI.Apply(palm_body_prim)
    palm_mass_api.CreateMassAttr(GRIPPER_PALM_PROXY_MASS)
    palm_mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    palm_mass_api.CreateDiagonalInertiaAttr().Set(
        Gf.Vec3f(
            GRIPPER_PALM_PROXY_INERTIA,
            GRIPPER_PALM_PROXY_INERTIA,
            GRIPPER_PALM_PROXY_INERTIA,
        )
    )
    palm_mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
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
        drive.GetStiffnessAttr().Set(
            0.5 * ROBOTIQ_2F85_DEFAULT_FORCE / ROBOTIQ_PAD_DESIGN_COMPRESSION
        )
        drive.GetDampingAttr().Set(300.0)
        drive.GetMaxForceAttr().Set(0.5 * ROBOTIQ_2F85_DEFAULT_FORCE)
        drive.GetTargetPositionAttr().Set(target)
        drives.append(drive)
    gripper = PhysicalRobotiq2F85Gripper(left_finger, right_finger, stem, palm, drives[0], drives[1])
    set_prim_visible(LEFT_FINGER_PATH, False)
    set_prim_visible(RIGHT_FINGER_PATH, False)
    print(
        "Robotiq 2F-85 friction-contact model configured: "
        f"max_width={ROBOTIQ_2F85_MAX_WIDTH * 1000.0:.1f} mm, "
        f"no_load_close_target={GRIPPER_CLOSED_APERTURE * 1000.0:.1f} mm, "
        f"battery_contact_width={BATTERY_SIZE[1] * 1000.0:.1f} mm, "
        f"pad_size={np.round(np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]) * 1000.0, 1)} mm, "
        f"shell_mu={BATTERY_SHELL_STATIC_FRICTION:.2f}/{BATTERY_SHELL_DYNAMIC_FRICTION:.2f}, "
        f"rubber_mu={ROBOTIQ_PAD_STATIC_FRICTION:.2f}/{ROBOTIQ_PAD_DYNAMIC_FRICTION:.2f}, "
        f"combine=min, total_clamp_force_limit={ROBOTIQ_2F85_DEFAULT_FORCE:.0f} N, "
        "visible/collision contact planes=coincident"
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
    battery_carrier_contact_view = RigidContactView(
        prim_paths_expr="/World/*Battery",
        filter_paths_expr=carrier_collision_paths,
        name="battery_carrier_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=256,
    )
    gripper_carrier_contact_view = RigidContactView(
        prim_paths_expr="/World/PhysicalGripper/*",
        filter_paths_expr=carrier_collision_paths,
        name="gripper_carrier_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=256,
    )
    robot_carrier_contact_view = RigidContactView(
        prim_paths_expr="/World/Rizon4/*",
        filter_paths_expr=carrier_collision_paths,
        name="robot_carrier_contact_view",
        prepare_contact_sensors=True,
        max_contact_count=512,
    )
    world.reset()
    for prim_path, expected_material_path in (
        ("/World/OldBattery", "/World/BatteryShellMaterial"),
        ("/World/NewBattery", "/World/BatteryShellMaterial"),
        (LEFT_FINGER_PATH, "/World/FingertipRubberMaterial"),
        (RIGHT_FINGER_PATH, "/World/FingertipRubberMaterial"),
    ):
        audit_physics_material_binding(prim_path, expected_material_path)
    bay_contact_view.initialize()
    old_bay_contact_view.initialize()
    gripper_bay_contact_view.initialize()
    battery_carrier_contact_view.initialize()
    gripper_carrier_contact_view.initialize()
    robot_carrier_contact_view.initialize()
    gripper.set_collisions_enabled(False)
    if not ARGS.headless:
        set_camera_view(
            eye=np.array([1.08, 0.72, 0.72]),
            target=np.array([0.47, -0.08, 0.30]),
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
        battery_carrier_contact_view,
        gripper_carrier_contact_view,
        robot_carrier_contact_view,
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
            battery_carrier_contact_view,
            gripper_carrier_contact_view,
            robot_carrier_contact_view,
        ) = build_world()
        controller = BatterySwapController(
            robot,
            gripper,
            old_battery,
            new_battery,
            old_bay_contact_view,
            bay_contact_view,
            gripper_bay_contact_view,
            battery_carrier_contact_view,
            gripper_carrier_contact_view,
            robot_carrier_contact_view,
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
        _, old_final_angle = limited_level_correction(old_final_orientation, np.pi)
        _, new_final_angle = limited_upright_correction(new_final_orientation, np.pi)
        flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
        rotation = quats_to_rot_matrices(flange_orientation)
        expected_tool_center = flange_position + rotation @ np.array([0.0, 0.0, FLANGE_TO_GRIP_POINT_OFFSET])
        left_position, _ = gripper.left_finger.get_world_pose()
        right_position, _ = gripper.right_finger.get_world_pose()
        mount_error = float(np.linalg.norm((left_position + right_position) / 2.0 - expected_tool_center))
        old_xy_error = float(np.linalg.norm(old_final_position[:2] - RECYCLE_POSITION[:2]))
        old_z_error = abs(float(old_final_position[2] - RECYCLE_POSITION[2]))
        gripper_status = gripper.interface_status()
        gripper_mount = gripper.mounting_summary()
        battery_model = battery_model_summary()
        new_seating = controller.battery_seating_status(new_final_position, new_final_orientation)
        new_lateral_error = float(new_seating["lateral_error_m"])
        new_axial_error = float(new_seating["axial_error_m"])
        print(f"Final old battery position: {np.round(old_final_position, 5)}")
        print(f"Final new battery position: {np.round(new_final_position, 5)}")
        print(
            f"Final battery angle error: old-level={np.rad2deg(old_final_angle):.2f} deg, "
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
            f"new={controller.max_new_grasp_slip * 1000.0:.2f}), "
            f"supported_recycle_axial_unload="
            f"{controller.max_supported_recycle_axial_unload * 1000.0:.2f} mm"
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
            f"official_visual={battery_model['battery_visual_length_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_visual_width_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_visual_height_m'] * 1000.0:.1f} mm, "
            f"inset_proxy={battery_model['battery_proxy_length_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_proxy_width_m'] * 1000.0:.1f}x"
            f"{battery_model['battery_proxy_height_m'] * 1000.0:.1f} mm, "
            f"mass={battery_model['battery_mass_kg']:.2f} kg, "
            f"bay_clearance={battery_model['bay_clearance_m'] * 1000.0:.1f} mm, "
            f"guide_length={battery_model['bay_guide_height_m'] * 1000.0:.1f} mm, "
            f"seat_tol_lateral/axial="
            f"{battery_model['seat_lateral_tolerance_m'] * 1000.0:.1f}/"
            f"{battery_model['seat_axial_tolerance_m'] * 1000.0:.1f} mm, "
            f"seat_yaw_tol={np.rad2deg(battery_model['seat_yaw_tolerance_rad']):.2f} deg, "
            f"slip_limit={battery_model['grasp_slip_limit_m'] * 1000.0:.1f} mm, "
            f"guide_liner_mu_s/d="
            f"{battery_model['bay_guide_liner_static_friction']:.2f}/"
            f"{battery_model['bay_guide_liner_dynamic_friction']:.2f}, "
            f"base_contact_k/c="
            f"{battery_model['bay_base_contact_stiffness_n_m']:.0f} N/m/"
            f"{battery_model['bay_base_contact_damping_ns_m']:.0f} N*s/m"
        )
        print(
            "New battery seating status: "
            f"seated={bool(new_seating['seated'])}, "
            f"lateral={float(new_seating['lateral_error_m']) * 1000.0:.2f} mm, "
            f"axial={float(new_seating['axial_error_m']) * 1000.0:.2f} mm, "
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
        print(
            "New battery insertion error: "
            f"lateral={new_lateral_error * 1000.0:.2f} mm, "
            f"axial={new_axial_error * 1000.0:.2f} mm"
        )
        print(f"Maximum lateral battery-bay contact force: {controller.max_lateral_bay_force:.2f} N")
        print(
            "Maximum old-battery extraction lateral force: "
            f"{controller.max_old_extraction_lateral_force:.2f} N"
        )
        print(f"Maximum gripper-bay contact force: {controller.max_gripper_bay_force:.2f} N")
        print(
            "Maximum non-interface ANAFI contact forces: "
            f"battery={controller.max_battery_carrier_force:.2f} N, "
            f"gripper={controller.max_gripper_carrier_force:.2f} N, "
            f"robot={controller.max_robot_carrier_force:.2f} N"
        )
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
            f"new_lateral_error_mm={new_lateral_error * 1000.0:.2f} "
            f"new_axial_error_mm={new_axial_error * 1000.0:.2f} "
            f"old_angle_deg={np.rad2deg(old_final_angle):.2f} "
            f"new_angle_deg={np.rad2deg(new_final_angle):.2f} "
            f"max_lateral_force_n={controller.max_lateral_bay_force:.2f} "
            f"max_old_extraction_lateral_force_n={controller.max_old_extraction_lateral_force:.2f} "
            f"max_gripper_bay_force_n={controller.max_gripper_bay_force:.2f} "
            f"max_battery_carrier_force_n={controller.max_battery_carrier_force:.2f} "
            f"max_gripper_carrier_force_n={controller.max_gripper_carrier_force:.2f} "
            f"max_robot_carrier_force_n={controller.max_robot_carrier_force:.2f} "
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
            f"supported_recycle_axial_unload_mm="
            f"{controller.max_supported_recycle_axial_unload * 1000.0:.2f} "
            f"flange_to_tcp_z_mm={gripper_mount['flange_to_tcp_z_m'] * 1000.0:.1f} "
            f"battery_visual_length_mm={battery_model['battery_visual_length_m'] * 1000.0:.1f} "
            f"battery_visual_width_mm={battery_model['battery_visual_width_m'] * 1000.0:.1f} "
            f"battery_visual_height_mm={battery_model['battery_visual_height_m'] * 1000.0:.1f} "
            f"battery_proxy_length_mm={battery_model['battery_proxy_length_m'] * 1000.0:.1f} "
            f"battery_proxy_width_mm={battery_model['battery_proxy_width_m'] * 1000.0:.1f} "
            f"battery_proxy_height_mm={battery_model['battery_proxy_height_m'] * 1000.0:.1f} "
            f"battery_mass_kg={battery_model['battery_mass_kg']:.2f} "
            f"bay_clearance_mm={battery_model['bay_clearance_m'] * 1000.0:.1f} "
            f"bay_guide_height_mm={battery_model['bay_guide_height_m'] * 1000.0:.1f} "
            f"bay_base_contact_stiffness_n_m="
            f"{battery_model['bay_base_contact_stiffness_n_m']:.1f} "
            f"bay_base_contact_damping_ns_m="
            f"{battery_model['bay_base_contact_damping_ns_m']:.1f} "
            f"bay_guide_liner_static_friction="
            f"{battery_model['bay_guide_liner_static_friction']:.2f} "
            f"bay_guide_liner_dynamic_friction="
            f"{battery_model['bay_guide_liner_dynamic_friction']:.2f} "
            f"seat_lateral_tolerance_mm="
            f"{battery_model['seat_lateral_tolerance_m'] * 1000.0:.1f} "
            f"seat_axial_tolerance_mm="
            f"{battery_model['seat_axial_tolerance_m'] * 1000.0:.1f} "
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
        if max(old_xy_error, old_z_error, new_lateral_error, new_axial_error) > 0.03:
            print("RESULT: FAILED - a battery is outside the 30 mm acceptance region")
            return 1
        if old_final_angle > np.deg2rad(2.0):
            print("RESULT: FAILED - old battery recycle level error exceeded 2 deg")
            return 1
        if new_final_angle > np.deg2rad(2.0):
            print("RESULT: FAILED - new battery insertion orientation exceeded 2 deg")
            return 1
        if controller.max_gripper_bay_force > GRIPPER_BAY_CONTACT_MAX_SAFE:
            print("RESULT: FAILED - gripper contacted the battery bay")
            return 1
        if max(
            controller.max_battery_carrier_force,
            controller.max_gripper_carrier_force,
            controller.max_robot_carrier_force,
        ) > ANAFI_CARRIER_CONTACT_MAX_SAFE:
            print("RESULT: FAILED - battery, gripper or robot contacted the non-interface ANAFI body")
            return 1
        if controller.max_lateral_bay_force > 1.0:
            print("RESULT: FAILED - insertion side force exceeded 1 N")
            return 1
        if controller.min_new_insertion_clearance < -0.0001:
            print("RESULT: FAILED - new battery geometrically penetrated side guide clearance")
            return 1
        if controller.min_old_extraction_clearance < -GUIDE_SOLVER_PENETRATION_MAX_SAFE:
            print("RESULT: FAILED - old battery exceeded guided-contact solver compliance")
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
