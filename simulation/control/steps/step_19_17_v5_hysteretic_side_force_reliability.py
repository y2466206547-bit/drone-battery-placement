#!/usr/bin/env python3
"""Step19.17-v5 hysteretic side-force unloading candidate."""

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
from tools import step_19_17_v5_hysteresis_force_control as hysteresis  # noqa: E402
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


class Step1917V5HystereticSideForceController(ParentController):
    """Keep directional unloading active through short force-observation dips."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v5_hysteresis_state = hysteresis.HysteresisState()
        self.step19_17_v5_last_report = None
        self.step19_17_v5_direction_counts = {
            "away_from_y_minus": 0,
            "away_from_y_plus": 0,
            "hold_y": 0,
        }

    def _apply_hysteretic_side_force_reference(self) -> bool:
        battery_position, _ = self.old_battery.get_world_pose()
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[3:5])):
            self._fail("Malformed y-minus/y-plus guide-force observation during old-battery extraction")
            return False
        y_minus_force = float(np.linalg.norm(force_matrix[3]))
        y_plus_force = float(np.linalg.norm(force_matrix[4]))
        try:
            decision = hysteresis.update_hysteretic_unload(
                y_minus_force,
                y_plus_force,
                self.step19_17_v5_hysteresis_state,
            )
        except ValueError as exc:
            self._fail(f"Invalid hysteretic guide-force observation: {exc}")
            return False
        self.step19_17_v5_hysteresis_state = decision.state
        # The accepted visual reference remains fixed by the release latch.
        # Current carried-pack Y is observable through the grasp transform; no
        # true bay pose or true clearance becomes a control input here.
        self.old_extraction_reference_position[1] = float(
            battery_position[1] + decision.target_offset_m
        )
        self.step19_17_v5_direction_counts[decision.label] += 1
        report = (decision.label, decision.state.below_exit_steps)
        if report != self.step19_17_v5_last_report or self.steps_in_state % 300 == 0:
            print(
                "  STEP19_17_V5_HYSTERETIC_UNLOAD: "
                f"y_minus/y_plus_n={y_minus_force:.3f}/{y_plus_force:.3f}, "
                f"direction={decision.label}, target_offset_mm={decision.target_offset_m * 1000.0:.3f}, "
                f"below_exit_steps={decision.state.below_exit_steps}, "
                f"enter/exit/deadband_n={hysteresis.ENTER_FORCE_N:.2f}/"
                f"{hysteresis.EXIT_FORCE_N:.2f}/{hysteresis.IMBALANCE_DEADBAND_N:.2f}, "
                f"exit_dwell_steps={hysteresis.EXIT_DWELL_STEPS}, true_bay_pose_used=False, "
                "true_clearance_used=False"
            )
            self.step19_17_v5_last_report = report
        return True

    def step(self) -> None:
        if self.state == "extract_old" and not self._apply_hysteretic_side_force_reference():
            return
        if self.state == "lift_new" and self.gripper.commanded_force < NEW_TRANSPORT_FORCE_N:
            self.gripper.command_close(force=NEW_TRANSPORT_FORCE_N)
            print(
                "  STEP19_17_V5_NEW_TRANSPORT_MARGIN: "
                f"force_n={NEW_TRANSPORT_FORCE_N:.1f}, "
                f"rated_max_n={base.ROBOTIQ_2F85_MAX_COMMAND_FORCE:.1f}, attachment=False"
            )
        super().step()


base.BatterySwapController = Step1917V5HystereticSideForceController


def main() -> int:
    print(
        "STEP19_17_V5_HYSTERETIC_SIDE_FORCE: "
        f"contact_close/new_transport_n={CONTACT_CLOSE_FORCE_N:.1f}/{NEW_TRANSPORT_FORCE_N:.1f}, "
        f"clearance_guard/release_mm={EXTRACTION_CLEARANCE_GUARD_M * 1000.0:.2f}/"
        f"{EXTRACTION_CLEARANCE_RELEASE_M * 1000.0:.2f}, "
        f"precenter/unload_step_mm={PRECENTER_MAX_STEP_M * 1000.0:.2f}/"
        f"{SUPPORT_UNLOAD_STEP_M * 1000.0:.2f}, "
        f"load_transfer_overlap_mm={LOAD_TRANSFER_OVERLAP_M * 1000.0:.1f}, "
        f"load_transfer_enable_n={LOAD_TRANSFER_SUPPORT_FORCE_N:.1f}, "
        f"enter/exit/deadband_n={hysteresis.ENTER_FORCE_N:.2f}/"
        f"{hysteresis.EXIT_FORCE_N:.2f}/{hysteresis.IMBALANCE_DEADBAND_N:.2f}, "
        f"exit_dwell_steps={hysteresis.EXIT_DWELL_STEPS}, "
        f"directional_reference_offset_mm={hysteresis.REFERENCE_OFFSET_M * 1000.0:.2f}, "
        "safety_threshold_change=False, learning_change=False, attachment=False"
    )
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())
