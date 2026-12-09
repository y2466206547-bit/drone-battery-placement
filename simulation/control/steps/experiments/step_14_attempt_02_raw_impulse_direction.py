#!/usr/bin/env python3
"""Flexiv Rizon 4 fixed-coordinate pick-and-place using Lula numerical IK.

This is the first baseline for the drone battery replacement project.  It
creates a clean scene and uses a Rizon 4 to remove an old parameterized
battery, place it at a recycle point, pick a new battery, and insert it into
the battery bay using physical two-finger contact.
No learned policy or motion planner is used: every arm target is solved by
Lula inverse kinematics.
"""

from __future__ import annotations

import argparse
import sys
import time

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without the Isaac Sim window")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=6000,
        help="Stop after this many physics steps (default: 6000)",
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
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.sensors.physics import ContactSensor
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
PHYSICAL_GRIPPER_ROOT_PATH = f"{END_EFFECTOR_PRIM_PATH}/Robotiq2F140"
LEFT_FINGER_PATH = "/World/PhysicalGripper/LeftFinger"
RIGHT_FINGER_PATH = "/World/PhysicalGripper/RightFinger"
GRIPPER_STEM_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperStem"
GRIPPER_MOUNT_PLATE_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperMountPlate"
GRIPPER_PALM_PATH = f"{END_EFFECTOR_PRIM_PATH}/GripperPalmVisual"
GRIPPER_PALM_BODY_PATH = "/World/PhysicalGripper/PalmBody"
GRIPPER_FIXED_JOINT_PATH = "/World/PhysicalGripper/FlangeFixedJoint"
LEFT_SLIDE_PATH = "/World/PhysicalGripper/LeftSlide"
RIGHT_SLIDE_PATH = "/World/PhysicalGripper/RightSlide"

BATTERY_SIZE = np.array([0.10, 0.05, 0.04])
BATTERY_MASS = 0.50
BATTERY_CENTER_Z = BATTERY_SIZE[2] / 2.0
BATTERY_BAY_POSITION = np.array([0.45, -0.25, BATTERY_CENTER_Z])
RECYCLE_POSITION = np.array([0.45, 0.25, BATTERY_CENTER_Z])
NEW_BATTERY_POSITION = np.array([0.62, 0.00, BATTERY_CENTER_Z])
BATTERY_BAY_CLEARANCE = 0.005
BATTERY_BAY_WALL_THICKNESS = 0.010
BATTERY_BAY_GUIDE_HEIGHT = 0.010

# Distance from the Rizon flange to the proxy fingertip center.
FLANGE_TO_GRIP_POINT_OFFSET = 0.20
APPROACH_CLEARANCE = 0.15
POSITION_TOLERANCE = 0.008
REQUIRED_STABLE_STEPS = 12
STATE_TIMEOUT_STEPS = 900
GRIPPER_OPEN_APERTURE = 0.09
GRIPPER_FAST_APERTURE = 0.060
GRIPPER_CLOSED_APERTURE = 0.030
FINGER_THICKNESS = 0.012
FINGER_LENGTH = 0.04
FINGER_WIDTH = 0.04
GRIPPER_COMMAND_STEPS = 90
GRIPPER_ALIGN_STEPS = 30
BATTERY_CLOSED_LOOP_TOLERANCE = 0.0015
BATTERY_CLOSED_LOOP_STABLE_STEPS = 12
BATTERY_CLOSED_LOOP_MAX_STEP = 0.003
BATTERY_YAW_TOLERANCE = np.deg2rad(0.5)
BATTERY_YAW_MAX_STEP = np.deg2rad(1.0)
INSERTION_CONTACT_FORCE = 3.0
INSERTION_ADMITTANCE_GAIN = 0.00005
INSERTION_MAX_DOWN_STEP = 0.00025
INSERTION_MAX_UP_STEP = 0.00020
# Measured deterministic XY displacement caused by opening the physical fingers.
# The pre-release target is biased in the opposite direction so that the battery
# settles at the bay center after contact forces disappear.
NEW_BATTERY_RELEASE_SHIFT = np.zeros(2)

# The flange local +Z points down in the world at this orientation.
TOOL_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))


def tool_position_for_object(object_center: np.ndarray, clearance: float = 0.0) -> np.ndarray:
    """Return flange position with the fingertip center at the object center."""
    result = object_center.copy()
    result[2] += FLANGE_TO_GRIP_POINT_OFFSET + clearance
    return result


def quaternion_yaw(quaternion: np.ndarray) -> float:
    """Return world-frame yaw from a scalar-first quaternion."""
    w, x, y, z = quaternion
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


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


def add_robotiq_visual_model(assets_root: str) -> None:
    """Attach a physics-free Robotiq visual shell to the flange."""
    gripper_asset = assets_root + "/Isaac/Robots/Robotiq/2F-140/2f140_instanceable.usd"
    add_reference_to_stage(gripper_asset, PHYSICAL_GRIPPER_ROOT_PATH)
    SingleXFormPrim(PHYSICAL_GRIPPER_ROOT_PATH).set_local_pose(
        translation=np.zeros(3),
        orientation=np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0]),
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


class PhysicalRobotiqGripper:
    """Mechanically constrained parallel gripper driven by prismatic joints."""

    def __init__(
        self,
        left_finger: DynamicCuboid,
        right_finger: DynamicCuboid,
        stem: VisualCuboid,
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
        self.collisions_enabled = False
        self.max_mount_error = 0.0
        self.max_base_mount_error = 0.0

    def open_step(self) -> None:
        self.aperture = min(
            GRIPPER_OPEN_APERTURE,
            self.aperture + (GRIPPER_OPEN_APERTURE - GRIPPER_CLOSED_APERTURE) / (GRIPPER_COMMAND_STEPS / 2),
        )
        self._write_drive_targets()

    def close_step(self) -> None:
        if self.aperture > GRIPPER_FAST_APERTURE:
            delta = (GRIPPER_OPEN_APERTURE - GRIPPER_FAST_APERTURE) / 30.0
        else:
            delta = (GRIPPER_FAST_APERTURE - GRIPPER_CLOSED_APERTURE) / 60.0
        self.aperture = max(
            GRIPPER_CLOSED_APERTURE,
            self.aperture - delta,
        )
        self._write_drive_targets()

    def _write_drive_targets(self) -> None:
        center_offset = self.aperture / 2.0 + FINGER_THICKNESS / 2.0
        self.left_drive.GetTargetPositionAttr().Set(center_offset)
        self.right_drive.GetTargetPositionAttr().Set(-center_offset)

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
        expected_palm = flange_position + rotation @ np.array([0.0, 0.0, 0.165])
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

    MOTION_STATES = {
        "approach_pick",
        "descend_pick",
        "lift",
        "transfer",
        "descend_place",
        "retreat",
    }

    def __init__(
        self,
        robot: Robot,
        gripper: PhysicalRobotiqGripper,
        old_battery: DynamicCuboid,
        new_battery: DynamicCuboid,
        insertion_sensor: ContactSensor,
    ) -> None:
        self.robot = robot
        self.gripper = gripper
        self.old_battery = old_battery
        self.new_battery = new_battery
        self.insertion_sensor = insertion_sensor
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
            "descend_recycle": tool_position_for_object(RECYCLE_POSITION, 0.015),
            "retreat_recycle": tool_position_for_object(RECYCLE_POSITION, APPROACH_CLEARANCE),
            "approach_new": tool_position_for_object(NEW_BATTERY_POSITION, APPROACH_CLEARANCE),
            "descend_new": tool_position_for_object(NEW_BATTERY_POSITION),
            "lift_new": tool_position_for_object(NEW_BATTERY_POSITION, APPROACH_CLEARANCE),
            "transfer_new": tool_position_for_object(BATTERY_BAY_POSITION, APPROACH_CLEARANCE),
            "descend_bay": tool_position_for_object(BATTERY_BAY_POSITION, 0.010),
            "retreat_bay": tool_position_for_object(BATTERY_BAY_POSITION, APPROACH_CLEARANCE),
        }
        self.MOTION_STATES = set(self.targets)
        self.sequence = [
            "approach_old",
            "descend_old",
            "align_old",
            "close_old",
            "lift_old",
            "transfer_old",
            "descend_recycle",
            "open_old",
            "retreat_recycle",
            "approach_new",
            "descend_new",
            "align_new",
            "close_new",
            "lift_new",
            "transfer_new",
            "descend_bay",
            "correct_new",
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
        self.insertion_force_baseline = 0.0
        self.max_insertion_force = 0.0
        self.filtered_insertion_force = 0.0
        self.max_lateral_contact_force = 0.0
        self.contact_debug_printed = False
        self.raw_contact_names_printed = False
        self.force_insertion_target: np.ndarray | None = None
        print(f"STATE -> {self.state}")

    def _active_battery(self) -> DynamicCuboid:
        return self.old_battery if self.state.endswith("old") or self.state in {
            "lift_old", "transfer_old", "descend_recycle", "open_old"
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
            set_battery_bay_collisions(True)
            print("  battery-bay guide collisions enabled for constrained insertion")
        print(f"STATE -> {self.state}")

    def _fail(self, reason: str) -> None:
        self.failed = True
        self.failure_reason = reason
        carb.log_error(reason)

    def _bay_contact_force(self) -> tuple[np.ndarray, float]:
        """Resolve raw bay/ground contact impulses into lateral and axial force."""
        frame = self.insertion_sensor.get_current_frame()
        total_impulse = np.zeros(3)
        contacts = frame.get("contacts", [])
        if contacts and not self.raw_contact_names_printed:
            print("  raw contact pairs:")
            for contact in contacts[:8]:
                print(
                    f"    {contact.get('body0')} <-> {contact.get('body1')}; "
                    f"impulse={np.round(np.asarray(contact['impulse'], dtype=float), 5)}"
                )
            self.raw_contact_names_printed = True
        for contact in contacts:
            body0 = str(contact.get("body0", ""))
            body1 = str(contact.get("body1", ""))
            pair = body0 + " " + body1
            if "BatteryBay" not in pair and "Ground" not in pair and "ground" not in pair:
                continue
            total_impulse += np.asarray(contact["impulse"], dtype=float)
        force = total_impulse / (1.0 / 60.0)
        lateral = force[:2]
        axial = abs(float(force[2]))
        self.max_lateral_contact_force = max(
            self.max_lateral_contact_force, float(np.linalg.norm(lateral))
        )
        return lateral, axial

    def step(self) -> None:
        if self.done or self.failed:
            return

        self.steps_in_state += 1
        if self.steps_in_state > STATE_TIMEOUT_STEPS:
            self._fail(f"State '{self.state}' timed out after {STATE_TIMEOUT_STEPS} steps")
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
                lateral_offset = float(np.linalg.norm(self.grasp_offset[:2]))
                if lateral_offset > 0.015:
                    self._fail(f"Grasp is off-center by {lateral_offset * 1000.0:.2f} mm")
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
            self.gripper.open_step()
            if self.steps_in_state >= GRIPPER_COMMAND_STEPS // 2:
                self._advance()
            return

        if self.state == "correct_new":
            # Correct the carried battery itself immediately before release.  The
            # one-shot grasp-offset compensation above cannot observe relative
            # slip accumulated during transfer and descent.
            battery_position, battery_orientation = self.new_battery.get_world_pose()
            battery_yaw = quaternion_yaw(battery_orientation)
            pre_release_target = BATTERY_BAY_POSITION[:2] - NEW_BATTERY_RELEASE_SHIFT
            battery_error = pre_release_target - battery_position[:2]
            battery_xy_error = float(np.linalg.norm(battery_error))
            lateral_force, _ = self._bay_contact_force()
            lateral_magnitude = float(np.linalg.norm(lateral_force))
            self.stable_steps = (
                self.stable_steps + 1
                if battery_xy_error <= BATTERY_CLOSED_LOOP_TOLERANCE
                and abs(battery_yaw) <= BATTERY_YAW_TOLERANCE
                else 0
            )
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                frame = self.insertion_sensor.get_current_frame()
                self.insertion_force_baseline = float(frame.get("force", 0.0))
                self.filtered_insertion_force = 0.0
                self.force_insertion_target, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
                self.raw_contact_names_printed = False
                print(
                    "  pre-release battery closed-loop error="
                    f"{battery_xy_error * 1000.0:.2f} mm; "
                    f"yaw={np.rad2deg(battery_yaw):.2f} deg; "
                    f"release-bias target={np.round(pre_release_target, 5)}"
                )
                self._advance()
                return

            flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            correction_norm = float(np.linalg.norm(battery_error))
            if correction_norm > BATTERY_CLOSED_LOOP_MAX_STEP:
                battery_error *= BATTERY_CLOSED_LOOP_MAX_STEP / correction_norm
            correction_target = flange_position.copy()
            if lateral_magnitude > 2.0:
                # Raw contact force points away from the wall; follow it to
                # unload the contact instead of continuing geometric pushing.
                correction_target[:2] += 0.0005 * lateral_force / lateral_magnitude
            else:
                correction_target[:2] += battery_error
            yaw_step = float(np.clip(-battery_yaw, -BATTERY_YAW_MAX_STEP, BATTERY_YAW_MAX_STEP))
            yaw_delta = np.array([np.cos(yaw_step / 2.0), 0.0, 0.0, np.sin(yaw_step / 2.0)])
            correction_orientation = quaternion_multiply(yaw_delta, flange_orientation)
            action, success = self.ik.compute_inverse_kinematics(
                target_position=correction_target,
                target_orientation=correction_orientation,
                position_tolerance=BATTERY_CLOSED_LOOP_TOLERANCE / 2.0,
                orientation_tolerance=0.05,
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

        if self.state == "force_insert_new":
            lateral_force, axial_force = self._bay_contact_force()
            insertion_force = axial_force
            self.filtered_insertion_force = 0.85 * self.filtered_insertion_force + 0.15 * insertion_force
            self.max_insertion_force = max(self.max_insertion_force, insertion_force)
            if not self.contact_debug_printed and (insertion_force > 0.0 or np.linalg.norm(lateral_force) > 0.0):
                print(
                    f"  directional contact: lateral={np.round(lateral_force, 2)} N, "
                    f"axial={insertion_force:.2f} N"
                )
                self.contact_debug_printed = True
            battery_position, _ = self.new_battery.get_world_pose()
            if self.steps_in_state % 100 == 0:
                flange_now, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
                print(
                    f"  insertion trace: battery_z={battery_position[2]:.5f}, "
                    f"flange_z={flange_now[2]:.5f}, target_z={self.force_insertion_target[2]:.5f}, "
                    f"axial={insertion_force:.2f} N"
                )
            force_error = self.filtered_insertion_force - INSERTION_CONTACT_FORCE
            force_stable = abs(force_error) <= 1.0 and battery_position[2] <= BATTERY_CENTER_Z + 0.005
            self.stable_steps = self.stable_steps + 1 if force_stable else 0
            if self.stable_steps >= BATTERY_CLOSED_LOOP_STABLE_STEPS:
                print(
                    f"  admittance insertion complete; filtered force={self.filtered_insertion_force:.2f} N, "
                    f"peak={self.max_insertion_force:.2f} N, "
                    f"battery z={battery_position[2]:.5f} m"
                )
                self._advance()
                return
            _, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
            if self.force_insertion_target is None:
                self.force_insertion_target, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
            z_step = float(
                np.clip(
                    INSERTION_ADMITTANCE_GAIN * force_error,
                    -INSERTION_MAX_DOWN_STEP,
                    INSERTION_MAX_UP_STEP,
                )
            )
            self.force_insertion_target[2] += z_step
            action, success = self.ik.compute_inverse_kinematics(
                target_position=self.force_insertion_target,
                target_orientation=flange_orientation,
                position_tolerance=0.00005,
                orientation_tolerance=0.01,
            )
            if not success or action.joint_positions is None:
                self.ik_failures += 1
                if self.ik_failures > 120:
                    self._fail("Numerical IK repeatedly failed during force-limited insertion")
                return
            self.ik_failures = 0
            current_joints = self.robot.get_joint_positions()
            action.joint_positions = current_joints + np.clip(
                action.joint_positions - current_joints, -0.002, 0.002
            )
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


def build_world() -> tuple[World, Robot, PhysicalRobotiqGripper, DynamicCuboid, DynamicCuboid, ContactSensor]:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    add_demo_lighting()
    add_battery_bay_guides(world)
    set_battery_bay_collisions(False)
    high_friction_material = PhysicsMaterial(
        prim_path="/World/HighFrictionMaterial",
        name="high_friction_material",
        static_friction=2.0,
        dynamic_friction=1.5,
        restitution=0.0,
    )

    robot_asset = assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd"
    add_reference_to_stage(robot_asset, ROBOT_PRIM_PATH)
    # Do not load a second Robotiq shell: the stem, palm and physical fingers
    # below are the single visible and collision-consistent gripper.
    robot = world.scene.add(Robot(prim_path=ROBOT_PRIM_PATH, name=ROBOT_NAME))
    robot.set_joints_default_state(
        positions=np.array([0.0, -0.5, 0.0002, 0.5, 0.0, 0.0, 0.0])
    )

    old_battery = world.scene.add(
        DynamicCuboid(
            prim_path="/World/OldBattery",
            name="old_battery",
            position=BATTERY_BAY_POSITION,
            size=1.0,
            scale=BATTERY_SIZE,
            color=np.array([0.1, 0.35, 0.95]),
            mass=BATTERY_MASS,
            physics_material=high_friction_material,
        )
    )
    new_battery = world.scene.add(
        DynamicCuboid(
            prim_path="/World/NewBattery",
            name="new_battery",
            position=NEW_BATTERY_POSITION,
            size=1.0,
            scale=BATTERY_SIZE,
            color=np.array([0.95, 0.45, 0.08]),
            mass=BATTERY_MASS,
            physics_material=high_friction_material,
        )
    )
    insertion_sensor = world.scene.add(
        ContactSensor(
            prim_path="/World/NewBattery/InsertionContactSensor",
            name="new_battery_insertion_contact_sensor",
            min_threshold=0.0,
            max_threshold=100000.0,
            radius=-1.0,
        )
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
    VisualCuboid(
        prim_path="/World/BatteryBay/Base",
        name="battery_bay_base",
        position=np.array([BATTERY_BAY_POSITION[0], BATTERY_BAY_POSITION[1], 0.002]),
        size=1.0,
        scale=np.array([0.14, 0.09, 0.004]),
        color=np.array([0.22, 0.22, 0.25]),
    )

    flange_position, flange_orientation = get_world_pose(END_EFFECTOR_PRIM_PATH)
    flange_rotation = quats_to_rot_matrices(flange_orientation)
    palm_position = flange_position + flange_rotation @ np.array([0.0, 0.0, 0.165])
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
            color=np.array([0.25, 0.25, 0.28]),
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
            color=np.array([0.25, 0.25, 0.28]),
            mass=0.20,
            physics_material=high_friction_material,
        )
    )
    stem = VisualCuboid(
        prim_path=GRIPPER_STEM_PATH,
        name="gripper_stem",
        position=flange_position,
        size=1.0,
        scale=np.array([0.055, 0.055, 0.15]),
        color=np.array([0.18, 0.18, 0.20]),
    )
    SingleXFormPrim(GRIPPER_STEM_PATH).set_local_pose(
        translation=np.array([0.0, 0.0, 0.085]), orientation=np.array([1.0, 0.0, 0.0, 0.0])
    )
    VisualCuboid(
        prim_path=GRIPPER_MOUNT_PLATE_PATH,
        name="gripper_mount_plate",
        position=flange_position,
        size=1.0,
        scale=np.array([0.11, 0.11, 0.025]),
        color=np.array([0.10, 0.10, 0.12]),
    )
    SingleXFormPrim(GRIPPER_MOUNT_PLATE_PATH).set_local_pose(
        translation=np.array([0.0, 0.0, 0.0]), orientation=np.array([1.0, 0.0, 0.0, 0.0])
    )
    VisualCuboid(
        prim_path=GRIPPER_PALM_PATH,
        name="gripper_palm_visual",
        position=palm_position,
        orientation=flange_orientation,
        size=1.0,
        scale=np.array([0.060, 0.14, 0.03]),
        color=np.array([0.18, 0.18, 0.20]),
    )
    SingleXFormPrim(GRIPPER_PALM_PATH).set_local_pose(
        translation=np.array([0.0, 0.0, 0.165]), orientation=np.array([1.0, 0.0, 0.0, 0.0])
    )
    stage = get_current_stage()
    palm_body_prim = UsdGeom.Xform.Define(stage, GRIPPER_PALM_BODY_PATH).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(palm_body_prim)
    UsdPhysics.MassAPI.Apply(palm_body_prim).CreateMassAttr(0.50)
    palm = SingleXFormPrim(GRIPPER_PALM_BODY_PATH)
    palm.set_world_pose(palm_position, flange_orientation)
    fixed_joint = UsdPhysics.FixedJoint.Define(stage, GRIPPER_FIXED_JOINT_PATH)
    fixed_joint.GetBody0Rel().SetTargets([Sdf.Path(END_EFFECTOR_PRIM_PATH)])
    fixed_joint.GetBody1Rel().SetTargets([Sdf.Path(GRIPPER_PALM_BODY_PATH)])
    fixed_joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.165))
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
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.035))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.GetExcludeFromArticulationAttr().Set(True)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.GetTypeAttr().Set("force")
        drive.GetStiffnessAttr().Set(5000.0)
        drive.GetDampingAttr().Set(200.0)
        drive.GetMaxForceAttr().Set(200.0)
        drive.GetTargetPositionAttr().Set(target)
        drives.append(drive)
    gripper = PhysicalRobotiqGripper(left_finger, right_finger, stem, palm, drives[0], drives[1])
    for battery_path in ("/World/OldBattery", "/World/NewBattery"):
        battery_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(get_current_stage().GetPrimAtPath(battery_path))
        battery_physx.CreateAngularDampingAttr(10.0)
        battery_physx.CreateLinearDampingAttr(0.5)
    world.reset()
    insertion_sensor.add_raw_contact_data_to_frame()
    gripper.set_collisions_enabled(False)
    if not ARGS.headless:
        set_camera_view(
            eye=np.array([1.05, 0.80, 0.58]),
            target=np.array([0.48, 0.00, 0.16]),
            camera_prim_path="/OmniverseKit_Persp",
        )
    return world, robot, gripper, old_battery, new_battery, insertion_sensor


def main() -> int:
    try:
        world, robot, gripper, old_battery, new_battery, insertion_sensor = build_world()
        controller = BatterySwapController(robot, gripper, old_battery, new_battery, insertion_sensor)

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

        if controller.failed:
            print(f"RESULT: FAILED - {controller.failure_reason}")
            return 1
        if not controller.done:
            print(f"RESULT: FAILED - global step limit ({ARGS.max_steps}) reached")
            return 1

        old_final_position, _ = old_battery.get_world_pose()
        new_final_position, _ = new_battery.get_world_pose()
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
        print(f"Final old battery position: {np.round(old_final_position, 5)}")
        print(f"Final new battery position: {np.round(new_final_position, 5)}")
        print(f"Final finger-center error: {mount_error * 1000.0:.2f} mm")
        print(f"Maximum finger-center deflection: {gripper.max_mount_error * 1000.0:.2f} mm")
        print(f"Maximum palm-to-flange mount error: {gripper.max_base_mount_error * 1000.0:.2f} mm")
        print(f"Old battery recycle error: xy={old_xy_error * 1000.0:.2f} mm, z={old_z_error * 1000.0:.2f} mm")
        print(f"New battery insertion error: xy={new_xy_error * 1000.0:.2f} mm, z={new_z_error * 1000.0:.2f} mm")
        print(f"Maximum insertion contact-force delta: {controller.max_insertion_force:.2f} N")
        print(f"Maximum lateral bay-contact force: {controller.max_lateral_contact_force:.2f} N")
        if mount_error > 0.005:
            print("RESULT: FAILED - final finger-center error exceeded 5 mm")
            return 1
        if gripper.max_base_mount_error > 0.002:
            print("RESULT: FAILED - palm-to-flange mount error exceeded 2 mm")
            return 1
        if gripper.max_mount_error > 0.015:
            print("RESULT: FAILED - moving gripper mount error exceeded 15 mm")
            return 1
        if max(old_xy_error, old_z_error, new_xy_error, new_z_error) > 0.03:
            print("RESULT: FAILED - a battery is outside the 30 mm acceptance region")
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
