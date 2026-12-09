#!/usr/bin/env python3
"""Shared 50 mm physical close/extract diagnostic for Step19.17-v9."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_19_17_v7_entry_anchor_slow_axial_reliability as v7  # noqa: E402


DIAGNOSTIC_TRAVEL_M = 0.050
ORIGINAL_Y_BIAS_M = -0.003
ORIGINAL_ROLL_BIAS_RAD = math.radians(-0.45)
ParentController = v7.base.BatterySwapController


class Step1917V9FactorizedDiagnosticController(ParentController):
    """Preserve v7 and stop only after a measured 50 mm extraction stroke."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v9_extract_start_x: float | None = None
        self.step19_17_v9_max_travel_m = 0.0
        self.step19_17_v9_max_y_minus_n = 0.0
        self.step19_17_v9_max_y_plus_n = 0.0
        self.step19_17_v9_max_wall_n = 0.0
        self.step19_17_v9_reported = False

    def _sample_v9_extract(self) -> None:
        battery_position, _ = self.old_battery.get_world_pose()
        if self.step19_17_v9_extract_start_x is None:
            self.step19_17_v9_extract_start_x = float(battery_position[0])
        self.step19_17_v9_max_travel_m = max(
            self.step19_17_v9_max_travel_m,
            float(self.step19_17_v9_extract_start_x - battery_position[0]),
        )
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0),
            dtype=float,
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[3:5])):
            self._fail("Malformed v9 YMinus/YPlus guide-force observation")
            return
        y_minus = float(np.linalg.norm(force_matrix[3]))
        y_plus = float(np.linalg.norm(force_matrix[4]))
        wall = float(np.linalg.norm(force_matrix[3:5].sum(axis=0)))
        self.step19_17_v9_max_y_minus_n = max(self.step19_17_v9_max_y_minus_n, y_minus)
        self.step19_17_v9_max_y_plus_n = max(self.step19_17_v9_max_y_plus_n, y_plus)
        self.step19_17_v9_max_wall_n = max(self.step19_17_v9_max_wall_n, wall)

    def _report_v9(self, outcome: str, state: str) -> None:
        if self.step19_17_v9_reported:
            return
        minimum_clearance = self.min_old_extraction_clearance
        clearance_mm = (
            minimum_clearance * 1000.0 if np.isfinite(minimum_clearance) else float("nan")
        )
        print(
            "STEP19_17_V9_FACTORIAL_RESULT: "
            f"outcome={outcome}, state={state}, "
            f"travel_mm={self.step19_17_v9_max_travel_m * 1000.0:.3f}, "
            f"max_y_minus_n={self.step19_17_v9_max_y_minus_n:.3f}, "
            f"max_y_plus_n={self.step19_17_v9_max_y_plus_n:.3f}, "
            f"max_wall_n={self.step19_17_v9_max_wall_n:.3f}, "
            f"max_grasp_slip_mm={self.max_grasp_slip * 1000.0:.3f}, "
            f"min_clearance_mm={clearance_mm:.6f}, "
            "full_task_success_claim=False"
        )
        self.step19_17_v9_reported = True

    def step(self) -> None:
        state_before = self.state
        if state_before == "extract_old":
            self._sample_v9_extract()
            if self.failed:
                self._report_v9("controller_failure", state_before)
                return
        ParentController.step(self)
        if state_before == "extract_old":
            if self.failed:
                self._report_v9("controller_failure", state_before)
                return
            self._sample_v9_extract()
            if self.failed:
                self._report_v9("controller_failure", state_before)
                return
            if self.step19_17_v9_max_travel_m >= DIAGNOSTIC_TRAVEL_M:
                self._report_v9("diagnostic_complete_50mm", state_before)
                self._fail(
                    "STEP19_17_V9_DIAGNOSTIC_COMPLETE: measured old-battery "
                    f"extraction travel reached {self.step19_17_v9_max_travel_m * 1000.0:.3f} mm"
                )
                return
            if self.state != "extract_old":
                self._report_v9("unexpected_full_extraction_before_50mm", self.state)
                self._fail("Step19.17-v9 extraction advanced state before the 50 mm diagnostic gate")
                return
        elif self.failed:
            self._report_v9("controller_failure_before_extract", state_before)


v7.base.BatterySwapController = Step1917V9FactorizedDiagnosticController


def main(arm: str, expected_y_bias_m: float, expected_roll_bias_rad: float) -> int:
    actual_y = float(v7.base.OLD_GRASP_MECHANICAL_Y_BIAS)
    actual_roll = float(v7.base.OLD_GRASP_MECHANICAL_ROLL_BIAS)
    if not math.isclose(actual_y, expected_y_bias_m, abs_tol=1e-15):
        raise RuntimeError(f"v9 Y bias mismatch for {arm}: {actual_y}")
    if not math.isclose(actual_roll, expected_roll_bias_rad, abs_tol=1e-15):
        raise RuntimeError(f"v9 roll bias mismatch for {arm}: {actual_roll}")
    print(
        "STEP19_17_V9_FACTORIZED_DIAGNOSTIC: "
        f"arm={arm}, mechanical_y_bias_mm={actual_y * 1000.0:.3f}, "
        f"mechanical_roll_bias_deg={math.degrees(actual_roll):.3f}, "
        f"diagnostic_travel_mm={DIAGNOSTIC_TRAVEL_M * 1000.0:.1f}, "
        "frozen_v7_controller=True, safety_threshold_change=False, "
        "learning_change=False, attachment=False, full_task_success_claim=False"
    )
    return v7.main()
