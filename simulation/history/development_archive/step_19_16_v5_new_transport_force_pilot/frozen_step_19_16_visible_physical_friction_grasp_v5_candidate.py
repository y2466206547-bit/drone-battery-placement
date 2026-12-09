#!/usr/bin/env python3
"""Step 19.16: render the real collision pads and prohibit transport attachment."""

from __future__ import annotations

from pathlib import Path
import sys
from types import MethodType

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

import pick_place_ik as base  # noqa: E402
from isaacsim.core.api.materials import PreviewSurface  # noqa: E402


VISIBLE_PAD_MATERIAL_PATH = "/World/Looks/Step19_16VisiblePhysicalRubberPad"
STEP19_16_CONTACT_CLOSE_FORCE_N = 40.0
IMPORTED_DECORATIVE_PAD_PATHS = (
    f"{base.ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/left_inner_finger_pad",
    f"{base.ROBOTIQ_VISUAL_ROOT_JOINT_PATH}/right_inner_finger_pad",
)


def _inward_pad_normal(
    pad_position: np.ndarray,
    pad_rotation: np.ndarray,
    battery_position: np.ndarray,
) -> np.ndarray:
    """Return the pad's real local-Y face normal pointing at the battery."""
    local_y = np.asarray(pad_rotation[:, 1], dtype=float)
    toward_battery = np.asarray(battery_position, dtype=float) - np.asarray(pad_position, dtype=float)
    return local_y if float(np.dot(local_y, toward_battery)) >= 0.0 else -local_y


def _ray_box_entry_distance(
    origin: np.ndarray,
    direction: np.ndarray,
    half_extents: np.ndarray,
) -> float | None:
    near = -float("inf")
    far = float("inf")
    for value, slope, half_extent in zip(origin, direction, half_extents):
        if abs(float(slope)) <= 1e-12:
            if abs(float(value)) > float(half_extent):
                return None
            continue
        first = (-float(half_extent) - float(value)) / float(slope)
        second = (float(half_extent) - float(value)) / float(slope)
        near = max(near, min(first, second))
        far = min(far, max(first, second))
        if near > far:
            return None
    return near if far >= near else None


def _finite_pad_face_gap_mm(
    pad_position: np.ndarray,
    pad_rotation: np.ndarray,
    battery_position: np.ndarray,
    battery_rotation: np.ndarray,
) -> float:
    """Worst local gap across the finite visible pad contact rectangle.

    The 20 mm pad is not an infinite plane. Rays start on a 3x3 grid of the
    rendered inward face and intersect the finite battery OBB. A positive
    entry distance is air gap and a negative one is PhysX compression.
    """
    normal = _inward_pad_normal(pad_position, pad_rotation, battery_position)
    local_y_sign = 1.0 if float(np.dot(normal, pad_rotation[:, 1])) >= 0.0 else -1.0
    half_x = 0.5 * base.FINGER_WIDTH
    half_y = 0.5 * base.FINGER_THICKNESS
    half_z = 0.5 * base.FINGER_LENGTH
    battery_half = 0.5 * np.asarray(base.BATTERY_SIZE, dtype=float)
    ray_direction_local = battery_rotation.T @ normal
    distances: list[float] = []
    for x_fraction in (-0.9, 0.0, 0.9):
        for z_fraction in (-0.9, 0.0, 0.9):
            face_point = pad_position + pad_rotation @ np.array(
                [x_fraction * half_x, local_y_sign * half_y, z_fraction * half_z]
            )
            origin_local = battery_rotation.T @ (face_point - battery_position)
            distance = _ray_box_entry_distance(
                origin_local,
                ray_direction_local,
                battery_half,
            )
            if distance is not None:
                distances.append(float(distance))
    if not distances:
        return float("inf")
    return 1000.0 * max(distances, key=abs)


def _contact_surface_gaps_mm(gripper: base.PhysicalRobotiq2F85Gripper, battery: object) -> tuple[float, float]:
    left_position, left_orientation = gripper.left_finger.get_world_pose()
    right_position, right_orientation = gripper.right_finger.get_world_pose()
    battery_position, battery_orientation = battery.get_world_pose()
    left_rotation = base.quats_to_rot_matrices(left_orientation)
    right_rotation = base.quats_to_rot_matrices(right_orientation)
    battery_rotation = base.quats_to_rot_matrices(battery_orientation)
    left_gap = _finite_pad_face_gap_mm(
        np.asarray(left_position, dtype=float),
        left_rotation,
        np.asarray(battery_position, dtype=float),
        battery_rotation,
    )
    right_gap = _finite_pad_face_gap_mm(
        np.asarray(right_position, dtype=float),
        right_rotation,
        np.asarray(battery_position, dtype=float),
        battery_rotation,
    )
    return left_gap, right_gap


_original_build_world = base.build_world


def _contact_limited_close_step(self: base.PhysicalRobotiq2F85Gripper) -> None:
    """Close gently until contact; extraction may still request full force later."""
    self.command_close(force=STEP19_16_CONTACT_CLOSE_FORCE_N)
    if self.aperture > base.GRIPPER_FAST_APERTURE:
        delta = (base.GRIPPER_OPEN_APERTURE - base.GRIPPER_FAST_APERTURE) / 30.0
    else:
        delta = (
            base.GRIPPER_FAST_APERTURE - base.GRIPPER_CLOSED_APERTURE
        ) / 60.0
    self._advance_aperture_toward_target(delta)


def _build_world_with_visible_physical_pads():
    result = _original_build_world()
    gripper = result[2]
    material = PreviewSurface(
        prim_path=VISIBLE_PAD_MATERIAL_PATH,
        color=np.array([0.035, 0.040, 0.045]),
        roughness=0.82,
        metallic=0.0,
    )
    for finger in (gripper.left_finger, gripper.right_finger):
        finger.set_visibility(True)
        finger.apply_visual_material(material)
        prim = base.get_current_stage().GetPrimAtPath(finger.prim_path)
        prim.SetCustomDataByKey("step19_16_visible_contact_authority", "same_prim_as_collision_and_friction")
    for path in IMPORTED_DECORATIVE_PAD_PATHS:
        base.set_prim_visible(path, False)
    gripper.close_step = MethodType(_contact_limited_close_step, gripper)
    print(
        "STEP19_16_VISIBLE_CONTACT_BASELINE: "
        "physical_collision_pads_visible=True, "
        "visible_surface_is_collision_prim=True, "
        "imported_decorative_pads_hidden=True, "
        "surface_gripper=False, "
        f"initial_contact_close_force_n={STEP19_16_CONTACT_CLOSE_FORCE_N:.1f}"
    )
    return result


class VisiblePhysicalFrictionController(base.BatterySwapController):
    """Keep both packs on the real opposed-pad contacts without attachment."""

    def _print_friction_contact(self, battery):
        super()._print_friction_contact(battery)
        left_gap_mm, right_gap_mm = _contact_surface_gaps_mm(self.gripper, battery)
        label = "old" if battery is self.old_battery else "new"
        print(
            f"  STEP19_16_CONTACT_SURFACE {label}: "
            f"left_gap_mm={left_gap_mm:.4f}, right_gap_mm={right_gap_mm:.4f}, "
            "visible_surface_is_collision_prim=True"
        )

    def step(self) -> None:
        if (
            self.state == "lift_new"
            and self.gripper.commanded_force < base.ROBOTIQ_2F85_OLD_TRANSPORT_FORCE
        ):
            self.gripper.command_close(force=base.ROBOTIQ_2F85_OLD_TRANSPORT_FORCE)
            print(
                "  STEP19_16_NEW_TRANSPORT_FORCE: "
                f"contact_close_n={STEP19_16_CONTACT_CLOSE_FORCE_N:.1f}, "
                f"new_transport_n={base.ROBOTIQ_2F85_OLD_TRANSPORT_FORCE:.1f}"
            )
        if (
            self.state == "extract_old"
            and self.gripper.commanded_force < base.ROBOTIQ_2F85_MAX_COMMAND_FORCE
        ):
            self.gripper.command_close(force=base.ROBOTIQ_2F85_MAX_COMMAND_FORCE)
            print(
                "  STEP19_16_STAGED_GRIP_FORCE: "
                f"contact_close_n={STEP19_16_CONTACT_CLOSE_FORCE_N:.1f}, "
                f"guide_extraction_n={base.ROBOTIQ_2F85_MAX_COMMAND_FORCE:.1f}, "
                f"free_transport_n={base.ROBOTIQ_2F85_OLD_TRANSPORT_FORCE:.1f}"
            )
        super().step()

    def _engage_old_transport_lock(self) -> None:
        if not self.gripper.is_grasping_battery(self.old_battery):
            self._fail(
                "Step19.16 friction-only transport requested without a verified opposed-pad grasp"
            )
            return
        if base.get_current_stage().GetPrimAtPath(base.OLD_BATTERY_TRANSPORT_JOINT_PATH).IsValid():
            self._fail("Step19.16 found a forbidden old-battery transport attachment")
            return
        print(
            "  STEP19_16_FRICTION_ONLY_TRANSPORT: "
            "fixed_joint_created=False, attachment=False, "
            "opposed_pad_contact_remains_authoritative=True"
        )

    def _release_old_transport_lock(self) -> None:
        if base.get_current_stage().GetPrimAtPath(base.OLD_BATTERY_TRANSPORT_JOINT_PATH).IsValid():
            self._fail("Step19.16 forbidden transport attachment existed at recycle release")


def apply_baseline() -> None:
    base.build_world = _build_world_with_visible_physical_pads
    base.BatterySwapController = VisiblePhysicalFrictionController


def main() -> int:
    apply_baseline()
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
