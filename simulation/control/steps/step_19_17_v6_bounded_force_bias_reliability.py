#!/usr/bin/env python3
"""Step19.17-v6 bounded force bias with axial extraction gating."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration_v9 as current  # noqa: E402
from steps import step_19_16_visible_physical_friction_grasp as physical  # noqa: E402
from tools import step_19_17_v6_bounded_force_bias_control as force_bias  # noqa: E402
from tools import step_30_9r2_parent_preserving_fallback as visual  # noqa: E402


CONTACT_CLOSE_FORCE_N = 50.0
NEW_TRANSPORT_FORCE_N = 120.0
EXTRACTION_CLEARANCE_GUARD_M = 0.00030
EXTRACTION_CLEARANCE_RELEASE_M = 0.00040
PRECENTER_MAX_STEP_M = 0.00010
SUPPORT_UNLOAD_STEP_M = 0.00008
LOAD_TRANSFER_OVERLAP_M = 0.200
LOAD_TRANSFER_SUPPORT_FORCE_N = 18.0


physical.apply_baseline()
physical.STEP19_16_CONTACT_CLOSE_FORCE_N = CONTACT_CLOSE_FORCE_N
base = physical.base
base.localize_multiview_shadow = visual.localize_multiview_shadow
base.OLD_EXTRACTION_CLEARANCE_GUARD = EXTRACTION_CLEARANCE_GUARD_M
base.OLD_EXTRACTION_CLEARANCE_RELEASE = EXTRACTION_CLEARANCE_RELEASE_M
base.OLD_EXTRACTION_CENTERING_MAX_STEP = PRECENTER_MAX_STEP_M
base.OLD_EXTRACTION_SUPPORT_UNLOAD_STEP = SUPPORT_UNLOAD_STEP_M
base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = LOAD_TRANSFER_OVERLAP_M
base.OLD_EXTRACTION_LOAD_TRANSFER_SUPPORT_FORCE = LOAD_TRANSFER_SUPPORT_FORCE_N


ParentController = base.BatterySwapController


class Step1917V6BoundedForceBiasController(ParentController):
    """Use an executed finite Y bias and stop axial progress while unloading."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v6_bias_state = force_bias.BoundedBiasState()
        self.step19_17_v6_frozen_reference_y = None
        self.step19_17_v6_axial_paused = False
        self.step19_17_v6_last_report = None
        original_compute = self.ik.compute_inverse_kinematics

        def extract_tolerance_compute(*call_args, **call_kwargs):
            if self.state == "extract_old" and "position_tolerance" in call_kwargs:
                call_kwargs["position_tolerance"] = min(
                    float(call_kwargs["position_tolerance"]),
                    force_bias.EXTRACT_IK_POSITION_TOLERANCE_M,
                )
            return original_compute(*call_args, **call_kwargs)

        self.ik.compute_inverse_kinematics = extract_tolerance_compute

    def _apply_bounded_force_bias(self) -> bool:
        if self.step19_17_v6_frozen_reference_y is None:
            self.step19_17_v6_frozen_reference_y = float(self.old_extraction_reference_position[1])
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[3:5])):
            self._fail("Malformed y-minus/y-plus guide-force observation during v6 extraction")
            return False
        y_minus_force = float(np.linalg.norm(force_matrix[3]))
        y_plus_force = float(np.linalg.norm(force_matrix[4]))
        try:
            decision = force_bias.update_bounded_force_bias(
                y_minus_force,
                y_plus_force,
                self.step19_17_v6_bias_state,
            )
        except ValueError as exc:
            self._fail(f"Invalid bounded force-bias observation: {exc}")
            return False
        self.step19_17_v6_bias_state = decision.state
        self.step19_17_v6_axial_paused = decision.axial_paused
        self.old_extraction_reference_position[1] = float(
            self.step19_17_v6_frozen_reference_y + decision.state.bias_m
        )
        report = (
            decision.label,
            decision.state.below_exit_steps,
            round(decision.state.bias_m, 7),
        )
        if report != self.step19_17_v6_last_report or self.steps_in_state % 300 == 0:
            print(
                "  STEP19_17_V6_BOUNDED_FORCE_BIAS: "
                f"y_minus/y_plus_n={y_minus_force:.3f}/{y_plus_force:.3f}, "
                f"direction={decision.label}, bias/bias_delta_mm="
                f"{decision.state.bias_m * 1000.0:.3f}/{decision.bias_delta_m * 1000.0:.3f}, "
                f"below_exit_steps={decision.state.below_exit_steps}, "
                f"axial_paused={decision.axial_paused}, "
                f"extract_ik_tolerance_mm={force_bias.EXTRACT_IK_POSITION_TOLERANCE_M * 1000.0:.3f}, "
                "true_bay_pose_used=False, true_clearance_used=False"
            )
            self.step19_17_v6_last_report = report
        return True

    def step(self) -> None:
        if self.state == "extract_old":
            if not self._apply_bounded_force_bias():
                return
            original_axial_step = base.OLD_EXTRACTION_UP_STEP
            if self.step19_17_v6_axial_paused:
                base.OLD_EXTRACTION_UP_STEP = 0.0
            try:
                ParentController.step(self)
            finally:
                base.OLD_EXTRACTION_UP_STEP = original_axial_step
            return
        if self.state == "lift_new" and self.gripper.commanded_force < NEW_TRANSPORT_FORCE_N:
            self.gripper.command_close(force=NEW_TRANSPORT_FORCE_N)
            print(
                "  STEP19_17_V6_NEW_TRANSPORT_MARGIN: "
                f"force_n={NEW_TRANSPORT_FORCE_N:.1f}, "
                f"rated_max_n={base.ROBOTIQ_2F85_MAX_COMMAND_FORCE:.1f}, attachment=False"
            )
        ParentController.step(self)


base.BatterySwapController = Step1917V6BoundedForceBiasController


def main() -> int:
    print(
        "STEP19_17_V6_BOUNDED_FORCE_BIAS_CONTROL: "
        f"enter/exit_n={force_bias.ENTER_FORCE_N:.2f}/{force_bias.EXIT_FORCE_N:.2f}, "
        f"exit_dwell_steps={force_bias.EXIT_DWELL_STEPS}, "
        f"bias_step_min/max_mm={force_bias.MIN_BIAS_STEP_M * 1000.0:.3f}/"
        f"{force_bias.MAX_BIAS_STEP_M * 1000.0:.3f}, "
        f"bias_budget_mm={force_bias.MAX_ABS_BIAS_M * 1000.0:.2f}, "
        f"extract_ik_tolerance_mm={force_bias.EXTRACT_IK_POSITION_TOLERANCE_M * 1000.0:.3f}, "
        "axial_pause_during_unload=True, safety_threshold_change=False, "
        "learning_change=False, attachment=False"
    )
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())
