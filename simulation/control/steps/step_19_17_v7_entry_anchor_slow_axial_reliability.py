#!/usr/bin/env python3
"""Step19.17-v7 entry-anchored force bias with bounded slow axial progress."""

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
from tools import step_19_17_v7_entry_anchor_control as entry_control  # noqa: E402
from tools import step_30_9r2_parent_preserving_fallback as visual  # noqa: E402


CONTACT_CLOSE_FORCE_N = 50.0
NEW_TRANSPORT_FORCE_N = 120.0


physical.apply_baseline()
physical.STEP19_16_CONTACT_CLOSE_FORCE_N = CONTACT_CLOSE_FORCE_N
base = physical.base
base.localize_multiview_shadow = visual.localize_multiview_shadow
base.OLD_EXTRACTION_CLEARANCE_GUARD = 0.00030
base.OLD_EXTRACTION_CLEARANCE_RELEASE = 0.00040
base.OLD_EXTRACTION_CENTERING_MAX_STEP = 0.00010
base.OLD_EXTRACTION_SUPPORT_UNLOAD_STEP = 0.00008
base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = 0.200
base.OLD_EXTRACTION_LOAD_TRANSFER_SUPPORT_FORCE = 18.0


ParentController = base.BatterySwapController


class Step1917V7EntryAnchorSlowAxialController(ParentController):
    """Anchor Y at extract entry and retain bounded progress during unloading."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v7_state = entry_control.EntryAnchorState()
        self.step19_17_v7_entry_battery_y = None
        self.step19_17_v7_slow_axial = False
        self.step19_17_v7_last_report = None
        original_compute = self.ik.compute_inverse_kinematics

        def extract_tolerance_compute(*call_args, **call_kwargs):
            if self.state == "extract_old" and "position_tolerance" in call_kwargs:
                call_kwargs["position_tolerance"] = min(
                    float(call_kwargs["position_tolerance"]),
                    entry_control.EXTRACT_IK_POSITION_TOLERANCE_M,
                )
            return original_compute(*call_args, **call_kwargs)

        self.ik.compute_inverse_kinematics = extract_tolerance_compute

    def _apply_entry_anchor_bias(self) -> bool:
        battery_position, _ = self.old_battery.get_world_pose()
        if self.step19_17_v7_entry_battery_y is None:
            self.step19_17_v7_entry_battery_y = float(battery_position[1])
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[3:5])):
            self._fail("Malformed y-minus/y-plus guide-force observation during v7 extraction")
            return False
        y_minus = float(np.linalg.norm(force_matrix[3]))
        y_plus = float(np.linalg.norm(force_matrix[4]))
        try:
            decision = entry_control.update_entry_anchor_bias(y_minus, y_plus, self.step19_17_v7_state)
        except ValueError as exc:
            self._fail(f"Invalid entry-anchor force observation: {exc}")
            return False
        self.step19_17_v7_state = decision.state
        self.step19_17_v7_slow_axial = decision.slow_axial
        self.old_extraction_reference_position[1] = float(
            self.step19_17_v7_entry_battery_y + decision.state.bias_m
        )
        report = (decision.label, decision.state.below_exit_steps, round(decision.state.bias_m, 7))
        if report != self.step19_17_v7_last_report or self.steps_in_state % 300 == 0:
            print(
                "  STEP19_17_V7_ENTRY_ANCHOR_CONTROL: "
                f"y_minus/y_plus_n={y_minus:.3f}/{y_plus:.3f}, direction={decision.label}, "
                f"entry_anchor_y_m={self.step19_17_v7_entry_battery_y:.6f}, "
                f"bias/bias_delta_mm={decision.state.bias_m * 1000.0:.3f}/"
                f"{decision.bias_delta_m * 1000.0:.3f}, "
                f"slow_axial={decision.slow_axial}, "
                f"active_axial_step_mm={entry_control.ACTIVE_AXIAL_STEP_M * 1000.0:.3f}, "
                f"extract_ik_tolerance_mm={entry_control.EXTRACT_IK_POSITION_TOLERANCE_M * 1000.0:.3f}, "
                "true_bay_pose_used=False, true_clearance_used=False"
            )
            self.step19_17_v7_last_report = report
        return True

    def step(self) -> None:
        if self.state == "extract_old":
            if not self._apply_entry_anchor_bias():
                return
            original_axial_step = base.OLD_EXTRACTION_UP_STEP
            if self.step19_17_v7_slow_axial:
                base.OLD_EXTRACTION_UP_STEP = entry_control.ACTIVE_AXIAL_STEP_M
            try:
                ParentController.step(self)
            finally:
                base.OLD_EXTRACTION_UP_STEP = original_axial_step
            return
        if self.state == "lift_new" and self.gripper.commanded_force < NEW_TRANSPORT_FORCE_N:
            self.gripper.command_close(force=NEW_TRANSPORT_FORCE_N)
            print(
                "  STEP19_17_V7_NEW_TRANSPORT_MARGIN: "
                f"force_n={NEW_TRANSPORT_FORCE_N:.1f}, "
                f"rated_max_n={base.ROBOTIQ_2F85_MAX_COMMAND_FORCE:.1f}, attachment=False"
            )
        ParentController.step(self)


base.BatterySwapController = Step1917V7EntryAnchorSlowAxialController


def main() -> int:
    print(
        "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL: "
        f"bias_budget_mm={entry_control.MAX_ABS_BIAS_M * 1000.0:.2f}, "
        f"active_axial_step_mm={entry_control.ACTIVE_AXIAL_STEP_M * 1000.0:.3f}, "
        f"extract_ik_tolerance_mm={entry_control.EXTRACT_IK_POSITION_TOLERANCE_M * 1000.0:.3f}, "
        "entry_measured_battery_y_anchor=True, safety_threshold_change=False, "
        "learning_change=False, attachment=False"
    )
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())
