#!/usr/bin/env python3
"""Paired 50 mm physical diagnostic for Step19.17-v10 grip adaptation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_19_17_v7_entry_anchor_slow_axial_reliability as v7  # noqa: E402
from tools import step_19_17_v10_adaptive_grip_force_control as grip_control  # noqa: E402


DIAGNOSTIC_TRAVEL_M = 0.050
ADAPTIVE_ENABLED = False
ARM_NAME = "unconfigured"
ParentController = v7.base.BatterySwapController


class Step1917V10AdaptiveGripDiagnosticController(ParentController):
    """Keep frozen v7 geometry and vary only post-unlock clamp-force policy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v10_force_state = grip_control.AdaptiveGripState()
        self.step19_17_v10_extract_start_x: float | None = None
        self.step19_17_v10_max_travel_m = 0.0
        self.step19_17_v10_max_wall_n = 0.0
        self.step19_17_v10_wall_samples_n: list[float] = []
        self.step19_17_v10_max_pad_normal_sum_n = 0.0
        self.step19_17_v10_pad_normal_sum_total_n = 0.0
        self.step19_17_v10_pad_sample_count = 0
        self.step19_17_v10_min_commanded_force_n = grip_control.NOMINAL_FORCE_N
        self.step19_17_v10_runtime_drive_updates = 0
        self.step19_17_v10_load_transfer_handoff = False
        self.step19_17_v10_reported = False

    def _instantaneous_slip_m(self) -> float:
        if self.grasp_slip_reference is None:
            return 0.0
        delta = self._battery_tool_offset(self.old_battery) - self.grasp_slip_reference
        return float(np.linalg.norm(delta))

    def _sample_extract(self) -> tuple[float, float]:
        battery_position, _ = self.old_battery.get_world_pose()
        if self.step19_17_v10_extract_start_x is None:
            self.step19_17_v10_extract_start_x = float(battery_position[0])
        self.step19_17_v10_max_travel_m = max(
            self.step19_17_v10_max_travel_m,
            float(self.step19_17_v10_extract_start_x - battery_position[0]),
        )
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0),
            dtype=float,
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[:7])):
            self._fail("Malformed v10 guide/pad force observation")
            return 0.0, 0.0
        wall_force = float(np.linalg.norm(force_matrix[3:5].sum(axis=0)))
        left_position, _ = self.gripper.left_finger.get_world_pose()
        right_position, _ = self.gripper.right_finger.get_world_pose()
        pad_axis = right_position - left_position
        pad_axis /= max(float(np.linalg.norm(pad_axis)), 1e-9)
        pad_normal_sum = abs(float(np.dot(force_matrix[1], pad_axis))) + abs(
            float(np.dot(force_matrix[2], pad_axis))
        )
        self.step19_17_v10_max_wall_n = max(self.step19_17_v10_max_wall_n, wall_force)
        self.step19_17_v10_wall_samples_n.append(wall_force)
        self.step19_17_v10_max_pad_normal_sum_n = max(
            self.step19_17_v10_max_pad_normal_sum_n, pad_normal_sum
        )
        self.step19_17_v10_pad_normal_sum_total_n += pad_normal_sum
        self.step19_17_v10_pad_sample_count += 1
        return wall_force, self._instantaneous_slip_m()

    def _apply_adaptive_force(self, wall_force_n: float, slip_m: float) -> None:
        try:
            decision = grip_control.update_adaptive_grip(
                wall_force_n, slip_m, self.step19_17_v10_force_state
            )
        except ValueError as exc:
            self._fail(f"Invalid v10 adaptive-grip observation: {exc}")
            return
        self.step19_17_v10_force_state = decision.state
        if not decision.command_required:
            return
        self.gripper.command_close(force=decision.state.force_n)
        expected_per_pad = 0.5 * decision.state.force_n
        actual_left = float(self.gripper.left_drive.GetMaxForceAttr().Get())
        actual_right = float(self.gripper.right_drive.GetMaxForceAttr().Get())
        expected_stiffness = expected_per_pad / v7.base.ROBOTIQ_PAD_DESIGN_COMPRESSION
        actual_left_stiffness = float(self.gripper.left_drive.GetStiffnessAttr().Get())
        actual_right_stiffness = float(self.gripper.right_drive.GetStiffnessAttr().Get())
        if not (
            np.isclose(actual_left, expected_per_pad)
            and np.isclose(actual_right, expected_per_pad)
            and np.isclose(actual_left_stiffness, expected_stiffness)
            and np.isclose(actual_right_stiffness, expected_stiffness)
        ):
            self._fail("v10 force command did not update both physical USD drives")
            return
        self.step19_17_v10_runtime_drive_updates += 1
        self.step19_17_v10_min_commanded_force_n = min(
            self.step19_17_v10_min_commanded_force_n,
            decision.state.force_n,
        )
        print(
            "  STEP19_17_V10_ADAPTIVE_FORCE_EVENT: "
            f"reason={decision.reason}, wall_n={wall_force_n:.3f}, "
            f"slip/slip_rate_mm={slip_m * 1000.0:.3f}/"
            f"{decision.slip_rate_m_per_step * 1000.0:.3f}, "
            f"command_force_n={decision.state.force_n:.1f}, "
            f"per_pad_limit_n={expected_per_pad:.1f}, recovery_latched="
            f"{decision.state.recovery_latched}"
        )

    def _report(self, outcome: str, state: str) -> None:
        if self.step19_17_v10_reported:
            return
        mean_pad = self.step19_17_v10_pad_normal_sum_total_n / max(
            self.step19_17_v10_pad_sample_count, 1
        )
        wall_samples = np.asarray(self.step19_17_v10_wall_samples_n, dtype=float)
        mean_wall = float(np.mean(wall_samples)) if wall_samples.size else 0.0
        p95_wall = float(np.percentile(wall_samples, 95.0)) if wall_samples.size else 0.0
        wall_excess_impulse = float(
            np.maximum(wall_samples - grip_control.WALL_FORCE_ENTER_N, 0.0).sum()
            / 60.0
        )
        force_state = self.step19_17_v10_force_state
        print(
            "STEP19_17_V10_ADAPTIVE_GRIP_RESULT: "
            f"arm={ARM_NAME}, outcome={outcome}, state={state}, "
            f"travel_mm={self.step19_17_v10_max_travel_m * 1000.0:.3f}, "
            f"max/mean/p95_wall_n={self.step19_17_v10_max_wall_n:.3f}/"
            f"{mean_wall:.3f}/{p95_wall:.3f}, "
            f"wall_excess_impulse_n_s={wall_excess_impulse:.6f}, "
            f"max_pad_normal_sum_n={self.step19_17_v10_max_pad_normal_sum_n:.3f}, "
            f"mean_pad_normal_sum_n={mean_pad:.3f}, "
            f"max_grasp_slip_mm={self.max_grasp_slip * 1000.0:.3f}, "
            f"min_commanded_force_n={self.step19_17_v10_min_commanded_force_n:.1f}, "
            f"reductions={force_state.reduction_count}, recoveries={force_state.recovery_count}, "
            f"runtime_drive_updates={self.step19_17_v10_runtime_drive_updates}, "
            f"load_transfer_handoff={self.step19_17_v10_load_transfer_handoff}, "
            "full_task_success_claim=False"
        )
        self.step19_17_v10_reported = True

    def step(self) -> None:
        state_before = self.state
        if state_before == "extract_old":
            wall_force, slip = self._sample_extract()
            if self.failed:
                self._report("controller_failure", state_before)
                return
            if ADAPTIVE_ENABLED and not self.old_extraction_load_transfer_executed:
                self._apply_adaptive_force(wall_force, slip)
                if self.failed:
                    self._report("controller_failure", state_before)
                    return
        ParentController.step(self)
        if state_before == "extract_old":
            if self.old_extraction_load_transfer_executed and not self.step19_17_v10_load_transfer_handoff:
                self.step19_17_v10_load_transfer_handoff = True
                print(
                    "  STEP19_17_V10_LOAD_TRANSFER_HANDOFF: "
                    f"parent_command_force_n={self.gripper.commanded_force:.1f}, "
                    "adaptive_override_after_handoff=False"
                )
            if self.failed:
                self._report("controller_failure", state_before)
                return
            self._sample_extract()
            if self.failed:
                self._report("controller_failure", state_before)
                return
            if self.step19_17_v10_max_travel_m >= DIAGNOSTIC_TRAVEL_M:
                self._report("diagnostic_complete_50mm", state_before)
                self._fail(
                    "STEP19_17_V10_DIAGNOSTIC_COMPLETE: measured old-battery "
                    f"extraction travel reached {self.step19_17_v10_max_travel_m * 1000.0:.3f} mm"
                )
                return
            if self.state != "extract_old":
                self._report("unexpected_full_extraction_before_50mm", self.state)
                self._fail("Step19.17-v10 advanced state before the 50 mm diagnostic gate")
                return
        elif self.failed:
            self._report("controller_failure_before_extract", state_before)


v7.base.BatterySwapController = Step1917V10AdaptiveGripDiagnosticController


def main() -> int:
    if ARM_NAME not in {"current_50n", "adaptive_bounded"}:
        raise RuntimeError(f"invalid v10 arm: {ARM_NAME}")
    print(
        "STEP19_17_V10_ADAPTIVE_GRIP_DIAGNOSTIC: "
        f"arm={ARM_NAME}, adaptive_enabled={ADAPTIVE_ENABLED}, "
        f"nominal/min/decrement_force_n={grip_control.NOMINAL_FORCE_N:.1f}/"
        f"{grip_control.MINIMUM_FORCE_N:.1f}/{grip_control.FORCE_DECREMENT_N:.1f}, "
        f"wall_enter_n={grip_control.WALL_FORCE_ENTER_N:.1f}, "
        f"slip_recovery_mm={grip_control.SLIP_RECOVERY_M * 1000.0:.1f}, "
        "close_and_release_force_unchanged=True, original_y_roll_bias=True, "
        "safety_threshold_change=False, learning_change=False, attachment=False, "
        "full_task_success_claim=False"
    )
    return v7.main()
