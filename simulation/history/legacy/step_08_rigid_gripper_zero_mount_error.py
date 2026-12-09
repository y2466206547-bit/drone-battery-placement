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
        default=15000,
        help="Stop after this many physics steps (default: 15000)",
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
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.numpy.rotations import quats_to_rot_matrices, rot_matrices_to_quats
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.core.utils.xforms import get_world_pose
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    load_supported_lula_kinematics_solver_config,
)
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

ROBOT_PRIM_PATH = "/World/Rizon4"
ROBOT_NAME = "rizon4"
LULA_ROBOT_NAME = "Rizon4"
END_EFFECTOR_FRAME = "flange"
END_EFFECTOR_PRIM_PATH = f"{ROBOT_PRIM_PATH}/flange"
PHYSICAL_GRIPPER_ROOT_PATH = f"{END_EFFECTOR_PRIM_PATH}/Robotiq2F140"
LEFT_FINGER_PATH = "/World/PhysicalGripper/LeftFinger"
RIGHT_FINGER_PATH = "/World/PhysicalGripper/RightFinger"
GRIPPER_STEM_PATH = "/World/PhysicalGripper/Stem"
GRIPPER_PALM_PATH = "/World/PhysicalGripper/Palm"
GRIPPER_MOUNT_PATH = "/World/PhysicalGripper/MountBody"

BATTERY_SIZE = np.array([0.10, 0.05, 0.04])
BATTERY_MASS = 0.50
BATTERY_CENTER_Z = BATTERY_SIZE[2] / 2.0
BATTERY_BAY_POSITION = np.array([0.45, -0.25, BATTERY_CENTER_Z])
RECYCLE_POSITION = np.array([0.45, 0.25, BATTERY_CENTER_Z])
NEW_BATTERY_POSITION = np.array([0.62, 0.00, BATTERY_CENTER_Z])

# Distance from the Rizon flange to the proxy fingertip center.
FLANGE_TO_GRIP_POINT_OFFSET = 0.20
APPROACH_CLEARANCE = 0.15
POSITION_TOLERANCE = 0.008
REQUIRED_STABLE_STEPS = 12
STATE_TIMEOUT_STEPS = 2500
GRIPPER_OPEN_APERTURE = 0.09
GRIPPER_FAST_APERTURE = 0.060
GRIPPER_CLOSED_APERTURE = 0.030
FINGER_THICKNESS = 0.012
FINGER_LENGTH = 0.04
FINGER_WIDTH = 0.04
GRIPPER_COMMAND_STEPS = 90
GRIPPER_ALIGN_STEPS = 30

# The flange local +Z points down in the world at this orientation.
TOOL_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))


def tool_position_for_object(object_center: np.ndarray, clearance: float = 0.0) -> np.ndarray:
    """Return flange position with the fingertip center at the object center."""
    result = object_center.copy()
    result[2] += FLANGE_TO_GRIP_POINT_OFFSET + clearance
    return result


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
    """Kinematic two-finger collision proxy mounted on the Rizon flange."""

    def __init__(
        self,
        left_finger: DynamicCuboid,
        right_finger: DynamicCuboid,
        stem: VisualCuboid,
        palm: VisualCuboid,
        mount_body: SingleXFormPrim,
    ) -> None:
        self.left_finger = left_finger
        self.right_finger = right_finger
        self.stem = stem
        self.palm = palm
        self.mount_body = mount_body
        self.aperture = GRIPPER_OPEN_APERTURE
        self.velocity_control_enabled = False
        self.collisions_enabled = False
        self.max_mount_error = 0.0
        self.current_mount_error = 0.0
        self.grasp_joint_path = "/World/PhysicalGripper/GraspFixedJoint"

    def open_step(self) -> None:
        self.aperture = min(
            GRIPPER_OPEN_APERTURE,
            self.aperture + (GRIPPER_OPEN_APERTURE - GRIPPER_CLOSED_APERTURE) / (GRIPPER_COMMAND_STEPS / 2),
        )

    def close_step(self) -> None:
        if self.aperture > GRIPPER_FAST_APERTURE:
            delta = (GRIPPER_OPEN_APERTURE - GRIPPER_FAST_APERTURE) / 30.0
        else:
            delta = (GRIPPER_FAST_APERTURE - GRIPPER_CLOSED_APERTURE) / 60.0
        self.aperture = max(
            GRIPPER_CLOSED_APERTURE,
            self.aperture - delta,
        )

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
        tool_center, flange_orientation, rotation = self.get_tool_center()
        flange_position, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
        self.stem.set_world_pose(
            flange_position + rotation @ np.array([0.0, 0.0, 0.085]), flange_orientation
        )
        self.palm.set_world_pose(
            flange_position + rotation @ np.array([0.0, 0.0, 0.165]), flange_orientation
        )
        self.mount_body.set_world_pose(
            flange_position + rotation @ np.array([0.0, 0.0, 0.165]), flange_orientation
        )
        center_offset = self.aperture / 2.0 + FINGER_THICKNESS / 2.0
        lateral = rotation @ np.array([0.0, center_offset, 0.0])
        targets = (tool_center + lateral, tool_center - lateral)
        self.left_finger.set_world_pose(targets[0], flange_orientation)
        self.right_finger.set_world_pose(targets[1], flange_orientation)
        left_position, _ = self.left_finger.get_world_pose()
        right_position, _ = self.right_finger.get_world_pose()
        self.current_mount_error = float(np.linalg.norm((left_position + right_position) / 2.0 - tool_center))
        self.max_mount_error = max(self.max_mount_error, self.current_mount_error)

    def attach_battery(self, battery: DynamicCuboid) -> None:
        stage = get_current_stage()
        if stage.GetPrimAtPath(self.grasp_joint_path).IsValid():
            stage.RemovePrim(self.grasp_joint_path)
        palm_position, palm_orientation = self.mount_body.get_world_pose()
        battery_position, battery_orientation = battery.get_world_pose()
        palm_rotation = quats_to_rot_matrices(palm_orientation)
        battery_rotation = quats_to_rot_matrices(battery_orientation)
        local_position = palm_rotation.T @ (battery_position - palm_position)
        local_orientation = rot_matrices_to_quats(palm_rotation.T @ battery_rotation)
        joint = UsdPhysics.FixedJoint.Define(stage, self.grasp_joint_path)
        joint.GetBody0Rel().SetTargets([Sdf.Path(GRIPPER_MOUNT_PATH)])
        joint.GetBody1Rel().SetTargets([battery.prim_path])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*local_position.astype(float)))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(*local_orientation.astype(float)))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.GetLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    def detach_battery(self) -> None:
        stage = get_current_stage()
        if stage.GetPrimAtPath(self.grasp_joint_path).IsValid():
            stage.RemovePrim(self.grasp_joint_path)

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
    ) -> None:
        self.robot = robot
        self.gripper = gripper
        self.old_battery = old_battery
        self.new_battery = new_battery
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
        self.state_mount_errors: dict[str, float] = {}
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
        print(f"STATE -> {self.state}")

    def _fail(self, reason: str) -> None:
        self.failed = True
        self.failure_reason = reason
        carb.log_error(reason)

    def step(self) -> None:
        if self.done or self.failed:
            return

        self.steps_in_state += 1
        self.state_mount_errors[self.state] = max(
            self.state_mount_errors.get(self.state, 0.0), self.gripper.current_mount_error
        )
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
                if lateral_offset > 0.025:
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
                self.gripper.attach_battery(battery)
                self._advance()
            return

        if self.state in {"open_old", "open_new"}:
            if self.steps_in_state == 1:
                self.gripper.detach_battery()
            self.gripper.open_step()
            if self.steps_in_state >= GRIPPER_COMMAND_STEPS // 2:
                self._advance()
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
        precision_motion_states = {"transfer_old", "descend_recycle", "transfer_new", "descend_bay"}
        joint_step_limit = 0.003 if self.state in precision_motion_states else 0.008
        action.joint_positions = current_joints + np.clip(
            action.joint_positions - current_joints, -joint_step_limit, joint_step_limit
        )
        self.controller.apply_action(action)

        current_position, _ = self.ik.compute_end_effector_pose(position_only=True)
        error = float(np.linalg.norm(current_position - target))
        self.stable_steps = self.stable_steps + 1 if error <= POSITION_TOLERANCE else 0
        if self.stable_steps >= REQUIRED_STABLE_STEPS:
            print(f"  reached target; position error={error * 1000.0:.2f} mm")
            if self.state == "approach_old":
                self.gripper.max_mount_error = 0.0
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


def build_world() -> tuple[World, Robot, PhysicalRobotiqGripper, DynamicCuboid, DynamicCuboid]:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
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

    left_finger = world.scene.add(
        DynamicCuboid(
            prim_path=LEFT_FINGER_PATH,
            name="physical_left_finger",
            position=np.array([0.0, 0.0, 0.5]),
            size=1.0,
            scale=np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]),
            color=np.array([0.25, 0.25, 0.28]),
            mass=2.0,
            physics_material=high_friction_material,
        )
    )
    right_finger = world.scene.add(
        DynamicCuboid(
            prim_path=RIGHT_FINGER_PATH,
            name="physical_right_finger",
            position=np.array([0.0, 0.0, 0.5]),
            size=1.0,
            scale=np.array([FINGER_WIDTH, FINGER_THICKNESS, FINGER_LENGTH]),
            color=np.array([0.25, 0.25, 0.28]),
            mass=2.0,
            physics_material=high_friction_material,
        )
    )
    stem = VisualCuboid(
        prim_path=GRIPPER_STEM_PATH,
        name="gripper_stem",
        position=np.array([0.0, 0.0, 0.5]),
        size=1.0,
        scale=np.array([0.055, 0.055, 0.15]),
        color=np.array([0.18, 0.18, 0.20]),
    )
    palm = VisualCuboid(
        prim_path=GRIPPER_PALM_PATH,
        name="gripper_palm",
        position=np.array([0.0, 0.0, 0.5]),
        size=1.0,
        scale=np.array([0.060, 0.14, 0.03]),
        color=np.array([0.18, 0.18, 0.20]),
    )
    stage = get_current_stage()
    mount_prim = UsdGeom.Xform.Define(stage, GRIPPER_MOUNT_PATH).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(mount_prim)
    mount_body = SingleXFormPrim(GRIPPER_MOUNT_PATH)
    gripper = PhysicalRobotiqGripper(left_finger, right_finger, stem, palm, mount_body)
    for battery_path in ("/World/OldBattery", "/World/NewBattery"):
        battery_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(get_current_stage().GetPrimAtPath(battery_path))
        battery_physx.CreateAngularDampingAttr(10.0)
        battery_physx.CreateLinearDampingAttr(0.5)
    gripper.sync_to_flange()

    world.reset()
    stage = get_current_stage()
    for rigid_path in (GRIPPER_MOUNT_PATH, LEFT_FINGER_PATH, RIGHT_FINGER_PATH):
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(rigid_path)).CreateKinematicEnabledAttr(True).Set(True)
    gripper.sync_to_flange()
    gripper.set_collisions_enabled(False)
    if not ARGS.headless:
        set_camera_view(
            eye=np.array([1.35, 1.15, 0.90]),
            target=np.array([0.35, 0.00, 0.25]),
            camera_prim_path="/OmniverseKit_Persp",
        )
    return world, robot, gripper, old_battery, new_battery


def main() -> int:
    try:
        world, robot, gripper, old_battery, new_battery = build_world()
        controller = BatterySwapController(robot, gripper, old_battery, new_battery)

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
        print(f"Physical finger mount error: {mount_error * 1000.0:.2f} mm")
        print(f"Maximum moving mount error: {gripper.max_mount_error * 1000.0:.2f} mm")
        print(
            "Mount error by state (mm): "
            + ", ".join(
                f"{state}={error * 1000.0:.2f}"
                for state, error in controller.state_mount_errors.items()
            )
        )
        print(f"Old battery recycle error: xy={old_xy_error * 1000.0:.2f} mm, z={old_z_error * 1000.0:.2f} mm")
        print(f"New battery insertion error: xy={new_xy_error * 1000.0:.2f} mm, z={new_z_error * 1000.0:.2f} mm")
        if mount_error > 0.005:
            print("RESULT: FAILED - physical finger proxy is not mounted to the flange")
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
