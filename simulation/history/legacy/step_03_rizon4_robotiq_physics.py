#!/usr/bin/env python3
"""Flexiv Rizon 4 fixed-coordinate pick-and-place using Lula numerical IK.

This is the first baseline for the drone battery replacement project.  It
creates a clean scene, moves a Rizon 4 through a small state machine, picks a
dynamic cube with a virtual surface gripper, and places it at a fixed target.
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
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.core.utils.xforms import get_world_pose
from isaacsim.robot.manipulators.grippers import SurfaceGripper
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    load_supported_lula_kinematics_solver_config,
)
from isaacsim.storage.native import get_assets_root_path
from pxr import PhysxSchema, Usd, UsdPhysics

enable_extension("isaacsim.robot_setup.assembler")
simulation_app.update()
from isaacsim.robot_setup.assembler import RobotAssembler


ROBOT_PRIM_PATH = "/World/Rizon4"
ROBOT_NAME = "rizon4"
LULA_ROBOT_NAME = "Rizon4"
END_EFFECTOR_FRAME = "flange"
END_EFFECTOR_PRIM_PATH = f"{ROBOT_PRIM_PATH}/flange"
PHYSICAL_GRIPPER_ROOT_PATH = "/World/Robotiq2F140"
PHYSICAL_GRIPPER_BASE_PATH = f"{PHYSICAL_GRIPPER_ROOT_PATH}/robotiq_base_link"

CUBE_SIZE = 0.05
PICK_POSITION = np.array([0.45, -0.25, CUBE_SIZE / 2.0])
PLACE_POSITION = np.array([0.45, 0.25, CUBE_SIZE / 2.0])

# The official Rizon USD exposes flange as the terminal rigid body.  The
# temporary virtual suction point is 200 mm along flange local +Z.
FLANGE_TO_GRIP_POINT_OFFSET = 0.20
SURFACE_GRIPPER_TRANSLATE = FLANGE_TO_GRIP_POINT_OFFSET
APPROACH_CLEARANCE = 0.15
PICK_CONTACT_PENETRATION = 0.005
POSITION_TOLERANCE = 0.008
REQUIRED_STABLE_STEPS = 12
STATE_TIMEOUT_STEPS = 900

# The flange local +Z points down in the world at this orientation.
TOOL_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))


def tool_position_for_object(object_center: np.ndarray, clearance: float = 0.0) -> np.ndarray:
    """Return flange position for suction contact on the object's top face."""
    result = object_center.copy()
    result[2] += CUBE_SIZE / 2.0 + FLANGE_TO_GRIP_POINT_OFFSET + clearance
    return result


def add_and_mount_physical_robotiq_gripper(assets_root: str) -> None:
    """Load the physical 2F-140 and configure a kinematic flange mount."""
    gripper_asset = assets_root + "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd"
    add_reference_to_stage(gripper_asset, PHYSICAL_GRIPPER_ROOT_PATH)

    # Keep the Rizon (7 DOF) and gripper (10 DOF) as separate articulations.
    # A cross-articulation fixed joint becomes unstable after SurfaceGripper
    # release in Isaac Sim 4.5, so the gripper base is kinematic and its root
    # pose is synchronized to the flange before every physics step.
    stage = get_current_stage()
    root = stage.GetPrimAtPath(PHYSICAL_GRIPPER_ROOT_PATH)
    root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    for prim in Usd.PrimRange(root):
        for schema in list(prim.GetAppliedSchemas()):
            if str(schema).startswith("PhysxMimicJointAPI:"):
                instance_name = str(schema).split(":", 1)[1]
                prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, instance_name)

    base_prim = stage.GetPrimAtPath(PHYSICAL_GRIPPER_BASE_PATH)
    UsdPhysics.RigidBodyAPI(base_prim).CreateKinematicEnabledAttr(True).Set(True)
    assembler = RobotAssembler()
    assembler.mask_collisions(ROBOT_PRIM_PATH, PHYSICAL_GRIPPER_ROOT_PATH)
    assembler._set_joint_states_to_zero(ROBOT_PRIM_PATH)
    assembler._set_joint_states_to_zero(PHYSICAL_GRIPPER_ROOT_PATH)

    # The official physics asset already defines ten angular drives and a
    # fingertip material (static=0.9, dynamic=0.8, restitution=0).  Assert
    # those properties here so a future asset change fails visibly.
    drive_count = 0
    for prim in Usd.PrimRange(root):
        drive_count += sum(str(schema) == "PhysicsDriveAPI:angular" for schema in prim.GetAppliedSchemas())
    material_prim = stage.GetPrimAtPath(f"{PHYSICAL_GRIPPER_ROOT_PATH}/fingertip_material")
    material = UsdPhysics.MaterialAPI(material_prim)
    if drive_count != 10 or not material:
        raise RuntimeError(
            f"Unexpected Robotiq physics asset: angular_drives={drive_count}, "
            f"fingertip_material={bool(material)}"
        )
    print(
        "Robotiq physics: "
        f"10 angular drives; fingertip friction static={material.GetStaticFrictionAttr().Get():.2f}, "
        f"dynamic={material.GetDynamicFrictionAttr().Get():.2f}"
    )
    sync_physical_gripper_to_flange()


def sync_physical_gripper_to_flange() -> None:
    """Align gripper local +X with flange local +Z before a physics step."""
    RobotAssembler._move_obj_b_to_local_pos(
        END_EFFECTOR_PRIM_PATH,
        PHYSICAL_GRIPPER_ROOT_PATH,
        PHYSICAL_GRIPPER_BASE_PATH,
        np.zeros(3),
        np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0]),
    )


class FixedPickPlace:
    """Small deterministic state machine driven by numerical IK."""

    MOTION_STATES = {
        "approach_pick",
        "descend_pick",
        "lift",
        "transfer",
        "descend_place",
        "retreat",
    }

    def __init__(self, robot: Robot, gripper: SurfaceGripper) -> None:
        self.robot = robot
        self.gripper = gripper
        solver_config = load_supported_lula_kinematics_solver_config(LULA_ROBOT_NAME)
        if solver_config is None:
            raise RuntimeError(f"Isaac Sim has no Lula kinematics configuration for {LULA_ROBOT_NAME}")

        lula_solver = LulaKinematicsSolver(**solver_config)
        self.ik = ArticulationKinematicsSolver(robot, lula_solver, END_EFFECTOR_FRAME)
        self.controller = robot.get_articulation_controller()

        self.targets = {
            "approach_pick": tool_position_for_object(PICK_POSITION, APPROACH_CLEARANCE),
            "descend_pick": tool_position_for_object(PICK_POSITION, -PICK_CONTACT_PENETRATION),
            "lift": tool_position_for_object(PICK_POSITION, APPROACH_CLEARANCE),
            "transfer": tool_position_for_object(PLACE_POSITION, APPROACH_CLEARANCE),
            # Release slightly above the ground.  Driving to the exact ideal
            # contact height over-constrains the arm once the held cube first
            # touches the ground.
            "descend_place": tool_position_for_object(PLACE_POSITION, 0.015),
            "retreat": tool_position_for_object(PLACE_POSITION, APPROACH_CLEARANCE),
        }
        self.sequence = [
            "approach_pick",
            "descend_pick",
            "close_gripper",
            "lift",
            "transfer",
            "descend_place",
            "open_gripper",
            "retreat",
            "done",
        ]
        self.index = 0
        self.steps_in_state = 0
        self.stable_steps = 0
        self.ik_failures = 0
        self.failed = False
        self.failure_reason = ""
        print(f"STATE -> {self.state}")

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
        if self.steps_in_state > STATE_TIMEOUT_STEPS:
            self._fail(f"State '{self.state}' timed out after {STATE_TIMEOUT_STEPS} steps")
            return

        if self.state == "close_gripper":
            self.gripper.close()
            if not self.gripper.is_closed():
                self._fail("Surface gripper did not attach to the cube")
                return
            self._advance()
            return

        if self.state == "open_gripper":
            self.gripper.open()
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
        self.controller.apply_action(action)

        current_position, _ = self.ik.compute_end_effector_pose(position_only=True)
        error = float(np.linalg.norm(current_position - target))
        self.stable_steps = self.stable_steps + 1 if error <= POSITION_TOLERANCE else 0
        if self.stable_steps >= REQUIRED_STABLE_STEPS:
            print(f"  reached target; position error={error * 1000.0:.2f} mm")
            self._advance()


def build_world() -> tuple[World, Robot, SurfaceGripper, DynamicCuboid]:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()

    robot_asset = assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd"
    add_reference_to_stage(robot_asset, ROBOT_PRIM_PATH)
    add_and_mount_physical_robotiq_gripper(assets_root)
    robot = world.scene.add(Robot(prim_path=ROBOT_PRIM_PATH, name=ROBOT_NAME))
    robot.set_joints_default_state(
        positions=np.array([0.0, -0.5, 0.0002, 0.5, 0.0, 0.0, 0.0])
    )

    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/PickCube",
            name="pick_cube",
            position=PICK_POSITION,
            size=CUBE_SIZE,
            color=np.array([0.1, 0.35, 0.95]),
            mass=0.15,
        )
    )
    VisualCuboid(
        prim_path="/World/PlaceMarker",
        name="place_marker",
        position=np.array([PLACE_POSITION[0], PLACE_POSITION[1], 0.001]),
        size=0.08,
        scale=np.array([1.0, 1.0, 0.02]),
        color=np.array([0.1, 0.8, 0.2]),
    )

    gripper = SurfaceGripper(
        end_effector_prim_path=END_EFFECTOR_PRIM_PATH,
        translate=SURFACE_GRIPPER_TRANSLATE,
        direction="z",
        grip_threshold=0.03,
        force_limit=1.0e4,
        torque_limit=1.0e3,
    )
    gripper.set_default_state(opened=True)

    world.reset()
    if not ARGS.headless:
        set_camera_view(
            eye=np.array([1.35, 1.15, 0.90]),
            target=np.array([0.35, 0.00, 0.25]),
            camera_prim_path="/OmniverseKit_Persp",
        )
    gripper.initialize(articulation_num_dofs=robot.num_dof)
    return world, robot, gripper, cube


def main() -> int:
    try:
        world, robot, gripper, cube = build_world()
        controller = FixedPickPlace(robot, gripper)

        for _ in range(ARGS.max_steps):
            if not simulation_app.is_running():
                break
            sync_physical_gripper_to_flange()
            world.step(render=not ARGS.headless)
            if ARGS.step_delay > 0.0:
                time.sleep(ARGS.step_delay)
            if world.is_playing():
                gripper.update()
                controller.step()
            if controller.done or controller.failed:
                # Let the released cube settle before measuring the result.
                for _ in range(120):
                    sync_physical_gripper_to_flange()
                    world.step(render=not ARGS.headless)
                break

        if controller.failed:
            print(f"RESULT: FAILED - {controller.failure_reason}")
            return 1
        if not controller.done:
            print(f"RESULT: FAILED - global step limit ({ARGS.max_steps}) reached")
            return 1

        final_position, _ = cube.get_world_pose()
        flange_position, _ = get_world_pose(END_EFFECTOR_PRIM_PATH)
        gripper_base_position, _ = get_world_pose(PHYSICAL_GRIPPER_BASE_PATH)
        mount_error = float(np.linalg.norm(gripper_base_position - flange_position))
        xy_error = float(np.linalg.norm(final_position[:2] - PLACE_POSITION[:2]))
        z_error = abs(float(final_position[2] - PLACE_POSITION[2]))
        print(f"Final cube position: {np.round(final_position, 5)}")
        print(f"Gripper mount error: {mount_error * 1000.0:.2f} mm")
        print(f"Placement error: xy={xy_error * 1000.0:.2f} mm, z={z_error * 1000.0:.2f} mm")
        if mount_error > 0.005:
            print("RESULT: FAILED - physical gripper is not rigidly mounted to the flange")
            return 1
        if xy_error > 0.03 or z_error > 0.03:
            print("RESULT: FAILED - cube is outside the 30 mm acceptance region")
            return 1

        print("RESULT: SUCCESS")
        if ARGS.keep_open and not ARGS.headless:
            print("Demo complete. Close the Isaac Sim window to exit.")
            while simulation_app.is_running():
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
