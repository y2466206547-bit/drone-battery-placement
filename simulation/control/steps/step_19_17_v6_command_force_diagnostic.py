#!/usr/bin/env python3
"""Step19.17-v6 read-only command/displacement/force trace over frozen v5."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np


def _pop_trace_argument() -> Path:
    option = "--step19-17-v6-trace"
    if option not in sys.argv:
        raise ValueError(f"{option} is required for the v6 diagnostic")
    index = sys.argv.index(option)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{option} requires a path")
    value = Path(sys.argv[index + 1]).expanduser().resolve()
    del sys.argv[index:index + 2]
    return value


TRACE_PATH = _pop_trace_argument()
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_19_17_v5_hysteretic_side_force_reliability as v5  # noqa: E402


base = v5.base
ParentController = base.BatterySwapController
TRACE_FIELDS = [
    "control_step",
    "steps_in_state",
    "battery_x_m",
    "battery_y_m",
    "battery_z_m",
    "battery_delta_x_m",
    "battery_delta_y_m",
    "battery_delta_z_m",
    "flange_x_m",
    "flange_y_m",
    "flange_z_m",
    "flange_delta_x_m",
    "flange_delta_y_m",
    "flange_delta_z_m",
    "y_minus_fx_n",
    "y_minus_fy_n",
    "y_minus_fz_n",
    "y_plus_fx_n",
    "y_plus_fy_n",
    "y_plus_fz_n",
    "y_minus_norm_n",
    "y_plus_norm_n",
    "wall_force_n",
    "direction",
    "below_exit_steps",
    "reference_y_m",
    "reference_error_y_m",
    "predicted_parent_y_step_m",
    "guide_overlap_m",
    "load_transfer_active",
    "clearance_guard_active",
    "axial_progress_allowed_by_force",
    "true_bay_pose_used_for_control",
    "true_clearance_used_for_control",
]


class Step1917V6CommandForceDiagnosticController(ParentController):
    """Record the frozen v5 closed-loop response without changing its command."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if TRACE_PATH.exists():
            raise FileExistsError(f"Refusing to overwrite v6 trace: {TRACE_PATH}")
        TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.step19_17_v6_stream = TRACE_PATH.open("x", newline="")
        self.step19_17_v6_writer = csv.DictWriter(self.step19_17_v6_stream, fieldnames=TRACE_FIELDS)
        self.step19_17_v6_writer.writeheader()
        self.step19_17_v6_stream.flush()
        self.step19_17_v6_previous_battery = None
        self.step19_17_v6_previous_flange = None
        self.step19_17_v6_control_step = 0

    def _apply_hysteretic_side_force_reference(self) -> bool:
        battery_position, _ = self.old_battery.get_world_pose()
        flange_position, _ = base.get_world_pose(base.END_EFFECTOR_PRIM_PATH)
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0), dtype=float
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7:
            return super()._apply_hysteretic_side_force_reference()
        y_minus = force_matrix[3].copy()
        y_plus = force_matrix[4].copy()
        wall_force = float(np.linalg.norm(y_minus + y_plus))
        result = super()._apply_hysteretic_side_force_reference()
        if not result:
            return False

        battery_delta = (
            np.zeros(3)
            if self.step19_17_v6_previous_battery is None
            else battery_position - self.step19_17_v6_previous_battery
        )
        flange_delta = (
            np.zeros(3)
            if self.step19_17_v6_previous_flange is None
            else flange_position - self.step19_17_v6_previous_flange
        )
        battery_front_x = float(battery_position[0] + base.BATTERY_SIZE[0] / 2.0)
        guide_overlap = battery_front_x - base.BATTERY_BAY_GUIDE_ENTRY_X
        lower_force = float(np.linalg.norm(force_matrix[5]))
        load_transfer_active = (
            guide_overlap <= base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP
            and lower_force < base.OLD_EXTRACTION_LOAD_TRANSFER_SUPPORT_FORCE
        )
        reference_error = float(self.old_extraction_reference_position[1] - battery_position[1])
        parent_limit = 0.00004 if load_transfer_active else 0.000005
        predicted_parent_y_step = float(np.clip(reference_error, -parent_limit, parent_limit))
        state = self.step19_17_v5_hysteresis_state
        if state.direction == 1:
            direction = "away_from_y_minus"
        elif state.direction == -1:
            direction = "away_from_y_plus"
        else:
            direction = "hold_y"
        self.step19_17_v6_control_step += 1
        self.step19_17_v6_writer.writerow({
            "control_step": self.step19_17_v6_control_step,
            "steps_in_state": self.steps_in_state,
            "battery_x_m": float(battery_position[0]),
            "battery_y_m": float(battery_position[1]),
            "battery_z_m": float(battery_position[2]),
            "battery_delta_x_m": float(battery_delta[0]),
            "battery_delta_y_m": float(battery_delta[1]),
            "battery_delta_z_m": float(battery_delta[2]),
            "flange_x_m": float(flange_position[0]),
            "flange_y_m": float(flange_position[1]),
            "flange_z_m": float(flange_position[2]),
            "flange_delta_x_m": float(flange_delta[0]),
            "flange_delta_y_m": float(flange_delta[1]),
            "flange_delta_z_m": float(flange_delta[2]),
            "y_minus_fx_n": float(y_minus[0]),
            "y_minus_fy_n": float(y_minus[1]),
            "y_minus_fz_n": float(y_minus[2]),
            "y_plus_fx_n": float(y_plus[0]),
            "y_plus_fy_n": float(y_plus[1]),
            "y_plus_fz_n": float(y_plus[2]),
            "y_minus_norm_n": float(np.linalg.norm(y_minus)),
            "y_plus_norm_n": float(np.linalg.norm(y_plus)),
            "wall_force_n": wall_force,
            "direction": direction,
            "below_exit_steps": state.below_exit_steps,
            "reference_y_m": float(self.old_extraction_reference_position[1]),
            "reference_error_y_m": reference_error,
            "predicted_parent_y_step_m": predicted_parent_y_step,
            "guide_overlap_m": guide_overlap,
            "load_transfer_active": bool(load_transfer_active),
            "clearance_guard_active": bool(self.old_extraction_clearance_guard_active),
            "axial_progress_allowed_by_force": wall_force <= 4.0 and lower_force <= base.OLD_EXTRACTION_SUPPORT_FORCE_MOVE,
            "true_bay_pose_used_for_control": False,
            "true_clearance_used_for_control": False,
        })
        self.step19_17_v6_stream.flush()
        self.step19_17_v6_previous_battery = battery_position.copy()
        self.step19_17_v6_previous_flange = flange_position.copy()
        return True


base.BatterySwapController = Step1917V6CommandForceDiagnosticController


def main() -> int:
    print(f"STEP19_17_V6_COMMAND_FORCE_DIAGNOSTIC: trace={TRACE_PATH}, control_change=False")
    return v5.main()


if __name__ == "__main__":
    raise SystemExit(main())
