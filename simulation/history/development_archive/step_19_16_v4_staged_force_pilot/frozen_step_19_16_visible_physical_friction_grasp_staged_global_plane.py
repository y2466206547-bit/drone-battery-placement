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


def _support_radius(axis: np.ndarray, rotation: np.ndarray, size: np.ndarray) -> float:
    return float(np.sum(np.abs(rotation.T @ axis) * (0.5 * size)))


def _inward_pad_normal(
    pad_position: np.ndarray,
    pad_rotation: np.ndarray,
    battery_position: np.ndarray,
) -> np.ndarray:
    """Return the pad's real local-Y face normal pointing at the battery."""
    local_y = np.asarray(pad_rotation[:, 1], dtype=float)
    toward_battery = np.asarray(battery_position, dtype=float) - np.asarray(pad_position, dtype=float)
    return local_y if float(np.dot(local_y, toward_battery)) >= 0.0 else -local_y


def _pad_normal_gap_mm(
    pad_position: np.ndarray,
    pad_rotation: np.ndarray,
    battery_position: np.ndarray,
    battery_rotation: np.ndarray,
) -> float:
    """Signed separation along the visible collision face normal.

    A positive value is an air gap; a small negative value is PhysX contact
    compression.  The pad-centre line is intentionally not used: the two
    force-limited prismatic bodies can deflect differentially in X/Z, and that
    line is not the normal of either rendered collision face.
    """
    normal = _inward_pad_normal(pad_position, pad_rotation, battery_position)
    center_distance = float(np.dot(normal, battery_position - pad_position))
    battery_radius = _support_radius(
        normal,
        battery_rotation,
        np.asarray(base.BATTERY_SIZE, dtype=float),
    )
    return 1000.0 * (center_distance - 0.5 * base.FINGER_THICKNESS - battery_radius)


def _contact_surface_gaps_mm(gripper: base.PhysicalRobotiq2F85Gripper, battery: object) -> tuple[float, float]:
    left_position, left_orientation = gripper.left_finger.get_world_pose()
    right_position, right_orientation = gripper.right_finger.get_world_pose()
    battery_position, battery_orientation = battery.get_world_pose()
    left_rotation = base.quats_to_rot_matrices(left_orientation)
    right_rotation = base.quats_to_rot_matrices(right_orientation)
    battery_rotation = base.quats_to_rot_matrices(battery_orientation)
    left_gap = _pad_normal_gap_mm(
        np.asarray(left_position, dtype=float),
        left_rotation,
        np.asarray(battery_position, dtype=float),
        battery_rotation,
    )
    right_gap = _pad_normal_gap_mm(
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
