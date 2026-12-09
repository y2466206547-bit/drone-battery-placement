#!/usr/bin/env python3
"""Final bounded Step19.17-v10-R4 adaptive-force integration probe.

The pure v10 supervisor is unchanged.  R4 changes only integration ordering:
after the complete inherited Step19.16/v7 controller runs, the supervisor's
35--50 N command is reasserted before the next physics step.  A slip warning
therefore latches 50 N before any later reduction can reach physics.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10r2_separated_load_transfer as r2  # noqa: E402


diagnostic = r2.diagnostic
base = diagnostic.v7.base
grip_control = diagnostic.grip_control
ParentController = diagnostic.ParentController
DIAGNOSTIC_TRAVEL_M = 0.050


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-12)
    cosine = float(np.clip(abs(np.dot(first, second)) / denominator, 0.0, 1.0))
    return float(np.rad2deg(np.arccos(cosine)))


class Step1917V10R4PostParentAdaptiveController(
    diagnostic.Step1917V10AdaptiveGripDiagnosticController
):
    """Run the frozen supervisor and keep its output authoritative in physics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v10r4_previous_physics_force_n = grip_control.NOMINAL_FORCE_N
        self.step19_17_v10r4_post_parent_updates = 0
        self.step19_17_v10r4_drive_readback_exact = True
        self.step19_17_v10r4_local_samples: dict[float, list[float]] = {}
        self.step19_17_v10r4_max_local_axis_line_angle_deg = 0.0
        self.step19_17_v10r4_max_slip_m = 0.0
        self.step19_17_v10r4_first_recovery_slip_m: float | None = None
        self.step19_17_v10r4_first_recovery_rate_m: float | None = None
        self.step19_17_v10r4_post_recovery_non_50_steps = 0
        self.step19_17_v10r4_reported = False

    def _sample_local_force(self, physics_force_n: float) -> None:
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0),
            dtype=float,
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[:7])):
            self._fail("Malformed Step19.17-v10-R4 contact matrix")
            return
        left_position, left_orientation = self.gripper.left_finger.get_world_pose()
        right_position, right_orientation = self.gripper.right_finger.get_world_pose()
        left_rotation = base.quats_to_rot_matrices(np.asarray(left_orientation, dtype=float))
        right_rotation = base.quats_to_rot_matrices(np.asarray(right_orientation, dtype=float))
        left_axis = np.asarray(left_rotation[:, 1], dtype=float)
        right_axis = np.asarray(right_rotation[:, 1], dtype=float)
        line_axis = np.asarray(right_position - left_position, dtype=float)
        line_axis /= max(float(np.linalg.norm(line_axis)), 1e-12)
        local_total = abs(float(np.dot(force_matrix[1], left_axis))) + abs(
            float(np.dot(force_matrix[2], right_axis))
        )
        self.step19_17_v10r4_local_samples.setdefault(float(physics_force_n), []).append(
            local_total
        )
        self.step19_17_v10r4_max_local_axis_line_angle_deg = max(
            self.step19_17_v10r4_max_local_axis_line_angle_deg,
            _angle_deg(left_axis, line_axis),
            _angle_deg(right_axis, line_axis),
        )

    def _reassert_after_parent(self, force_n: float) -> None:
        self.gripper.command_close(force=force_n)
        expected_per_pad = 0.5 * force_n
        expected_stiffness = expected_per_pad / base.ROBOTIQ_PAD_DESIGN_COMPRESSION
        values = (
            float(self.gripper.left_drive.GetMaxForceAttr().Get()),
            float(self.gripper.right_drive.GetMaxForceAttr().Get()),
            float(self.gripper.left_drive.GetStiffnessAttr().Get()),
            float(self.gripper.right_drive.GetStiffnessAttr().Get()),
        )
        exact = bool(
            np.isclose(values[0], expected_per_pad)
            and np.isclose(values[1], expected_per_pad)
            and np.isclose(values[2], expected_stiffness)
            and np.isclose(values[3], expected_stiffness)
        )
        self.step19_17_v10r4_drive_readback_exact &= exact
        self.step19_17_v10r4_post_parent_updates += 1
        if not exact:
            self._fail("Step19.17-v10-R4 post-parent drive readback failed")

    def _report_r4(self, outcome: str, state: str) -> None:
        if self.step19_17_v10r4_reported:
            return
        force_levels = sorted(self.step19_17_v10r4_local_samples)
        medians = [
            float(np.median(np.asarray(self.step19_17_v10r4_local_samples[level], dtype=float)))
            for level in force_levels
        ]
        counts = [len(self.step19_17_v10r4_local_samples[level]) for level in force_levels]
        force_state = self.step19_17_v10_force_state
        encode = lambda values: "/".join(f"{value:.4f}" for value in values)  # noqa: E731
        print(
            "STEP19_17_V10R4_ADAPTIVE_INTEGRATION_RESULT: "
            f"outcome={outcome}, state={state}, "
            f"travel_mm={self.step19_17_v10_max_travel_m * 1000.0:.4f}, "
            f"max_slip_mm={self.step19_17_v10r4_max_slip_m * 1000.0:.4f}, "
            f"min_force_n={self.step19_17_v10_min_commanded_force_n:.1f}, "
            f"final_force_n={force_state.force_n:.1f}, "
            f"reductions={force_state.reduction_count}, recoveries={force_state.recovery_count}, "
            f"recovery_latched={force_state.recovery_latched}, "
            f"first_recovery_slip_mm="
            f"{(-1.0 if self.step19_17_v10r4_first_recovery_slip_m is None else self.step19_17_v10r4_first_recovery_slip_m * 1000.0):.4f}, "
            f"first_recovery_rate_mm_per_step="
            f"{(-1.0 if self.step19_17_v10r4_first_recovery_rate_m is None else self.step19_17_v10r4_first_recovery_rate_m * 1000.0):.4f}, "
            f"post_recovery_non_50_steps={self.step19_17_v10r4_post_recovery_non_50_steps}, "
            f"post_parent_updates={self.step19_17_v10r4_post_parent_updates}, "
            f"drive_readback_exact={self.step19_17_v10r4_drive_readback_exact}, "
            f"load_transfer_handoff={self.old_extraction_load_transfer_executed}, "
            f"local_axis_line_max_deg={self.step19_17_v10r4_max_local_axis_line_angle_deg:.6f}, "
            f"force_levels_n={encode(force_levels)}, local_normal_medians_n={encode(medians)}, "
            f"sample_counts={'/'.join(str(value) for value in counts)}, "
            "full_task_success_claim=False"
        )
        self.step19_17_v10r4_reported = True

    def step(self) -> None:
        state_before = self.state
        if state_before != "extract_old":
            ParentController.step(self)
            if self.failed:
                self._report_r4("controller_failure_before_extract", state_before)
            return

        wall_force, slip = self._sample_extract()
        if self.failed:
            self._report_r4("controller_failure", state_before)
            return
        self._sample_local_force(self.step19_17_v10r4_previous_physics_force_n)
        if self.failed:
            self._report_r4("controller_failure", state_before)
            return
        self.step19_17_v10r4_max_slip_m = max(
            self.step19_17_v10r4_max_slip_m, slip
        )
        previous = self.step19_17_v10_force_state
        try:
            decision = grip_control.update_adaptive_grip(
                wall_force, slip, self.step19_17_v10_force_state
            )
        except ValueError as exc:
            self._fail(f"Invalid Step19.17-v10-R4 adaptive observation: {exc}")
            self._report_r4("controller_failure", state_before)
            return
        self.step19_17_v10_force_state = decision.state
        reduction_now = decision.state.reduction_count > previous.reduction_count
        recovery_now = decision.state.recovery_count > previous.recovery_count
        if reduction_now:
            self.step19_17_v10_min_commanded_force_n = min(
                self.step19_17_v10_min_commanded_force_n, decision.state.force_n
            )
        if recovery_now:
            self.step19_17_v10r4_first_recovery_slip_m = slip
            self.step19_17_v10r4_first_recovery_rate_m = decision.slip_rate_m_per_step
        if reduction_now or recovery_now:
            print(
                "  STEP19_17_V10R4_ADAPTIVE_EVENT: "
                f"reason={decision.reason}, wall_n={wall_force:.4f}, "
                f"slip/rate_mm={slip * 1000.0:.4f}/"
                f"{decision.slip_rate_m_per_step * 1000.0:.4f}, "
                f"previous/next_force_n={previous.force_n:.1f}/{decision.state.force_n:.1f}, "
                f"recovery_latched={decision.state.recovery_latched}"
            )

        ParentController.step(self)
        if self.failed:
            self._report_r4("controller_failure", state_before)
            return
        if self.old_extraction_load_transfer_executed:
            self._report_r4("unexpected_load_transfer_handoff", state_before)
            self._fail("Step19.17-v10-R4 entered the 235 N near-exit handoff before 50 mm")
            return
        desired_force = decision.state.force_n
        self._reassert_after_parent(desired_force)
        if self.failed:
            self._report_r4("controller_failure", state_before)
            return
        if decision.state.recovery_latched and not np.isclose(desired_force, 50.0):
            self.step19_17_v10r4_post_recovery_non_50_steps += 1
        self.step19_17_v10r4_previous_physics_force_n = desired_force

        if self.step19_17_v10_max_travel_m >= DIAGNOSTIC_TRAVEL_M:
            self._report_r4("diagnostic_complete_50mm", state_before)
            self._fail(
                "STEP19_17_V10R4_DIAGNOSTIC_COMPLETE: post-parent adaptive old-battery "
                f"extraction reached {self.step19_17_v10_max_travel_m * 1000.0:.4f} mm"
            )
            return
        if self.state != "extract_old":
            self._report_r4("unexpected_full_extraction_before_50mm", self.state)
            self._fail("Step19.17-v10-R4 advanced state before the 50 mm gate")


base.BatterySwapController = Step1917V10R4PostParentAdaptiveController


def main() -> int:
    print(
        "STEP19_17_V10R4_POST_PARENT_ADAPTIVE_INTEGRATION: "
        f"nominal/min/decrement_force_n={grip_control.NOMINAL_FORCE_N:.1f}/"
        f"{grip_control.MINIMUM_FORCE_N:.1f}/{grip_control.FORCE_DECREMENT_N:.1f}, "
        f"wall_enter_n={grip_control.WALL_FORCE_ENTER_N:.1f}, "
        f"slip_recovery_mm={grip_control.SLIP_RECOVERY_M * 1000.0:.1f}, "
        f"slip_rate_recovery_mm_per_step={grip_control.SLIP_RATE_RECOVERY_M_PER_STEP * 1000.0:.2f}, "
        "post_parent_every_step_authority=True, recovery_preempts_reduction=True, "
        "late_load_transfer_overlap_mm=15.0, local_pad_axis_audit=True, "
        "mechanical_bias_change=False, safety_threshold_change=False, "
        "learning_change=False, attachment=False, full_task_success_claim=False"
    )
    return diagnostic.v7.main()


if __name__ == "__main__":
    raise SystemExit(main())
