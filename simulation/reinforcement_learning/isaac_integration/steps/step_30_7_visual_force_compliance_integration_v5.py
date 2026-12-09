#!/usr/bin/env python3
"""Step-30.7 v5: calibrated proprioception and pre-shutdown evidence flush."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration as v1  # noqa: E402


CALIBRATION_PATH = ROOT / "results/step_30_7_grasp_transform_calibration_v1.json"
CALIBRATION = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
BATTERY_MINUS_TOOL_OFFSET_M = np.asarray(
    CALIBRATION["battery_minus_tool_offset_mm"], dtype=np.float64
) / 1000.0
if BATTERY_MINUS_TOOL_OFFSET_M.shape != (3,) or not np.all(
    np.isfinite(BATTERY_MINUS_TOOL_OFFSET_M)
):
    raise RuntimeError("Invalid frozen Step30.7 grasp-transform calibration")


class Step307V5Controller(v1.Step307Controller):
    """Repair the v4 sensor-coordinate contract without changing policy weights."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.step307_runtime_flush_count = 0

    def _estimated_battery_from_fk(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tool_center, _, _ = self.gripper.get_tool_center()
        flange_position, flange_orientation = v1.base.get_world_pose(
            v1.base.END_EFFECTOR_PRIM_PATH
        )
        estimated_battery = np.asarray(tool_center, dtype=float) + BATTERY_MINUS_TOOL_OFFSET_M
        return estimated_battery, np.asarray(flange_position), np.asarray(flange_orientation)

    def _policy_observation(self) -> tuple[np.ndarray, dict[str, float]]:
        if self.step307_bay_reference is None:
            # The parent visual pipeline has already applied its accepted
            # correction to this reference.  v4 added the same correction a
            # second time; v5 freezes the corrected reference exactly once.
            self.step307_bay_reference = np.asarray(
                self.new_bay_reference_position, dtype=float
            ).copy()
        observation, diagnostics = super()._policy_observation()
        diagnostics["offline_grasp_calibration_y_m"] = float(
            BATTERY_MINUS_TOOL_OFFSET_M[1]
        )
        diagnostics["offline_grasp_calibration_z_m"] = float(
            BATTERY_MINUS_TOOL_OFFSET_M[2]
        )
        return observation, diagnostics

    def _flush_policy_runtime(self, return_code: int = 1) -> None:
        output = v1.STEP_ARGS.policy_log
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = self.policy_log(return_code)
        self.step307_runtime_flush_count += 1
        payload.update({
            "schema": "step_30_7_visual_force_compliance_runtime_v5",
            "runtime_flush_count": self.step307_runtime_flush_count,
            "coordinate_contract": "single_visual_reference_plus_offline_calibrated_battery_minus_tool_transform",
            "grasp_transform_calibration_path": CALIBRATION_PATH.relative_to(ROOT).as_posix(),
            "grasp_transform_calibration_sha256": v1.sha256(CALIBRATION_PATH),
            "battery_minus_tool_offset_m": BATTERY_MINUS_TOOL_OFFSET_M.tolist(),
            "step30_6_shared_sealed_accessed_for_tuning": False
        })
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8"
        )
        temporary.replace(output)

    def _update_policy_action(self) -> bool:
        accepted = super()._update_policy_action()
        self._flush_policy_runtime(1)
        return accepted

    def _fail(self, reason: str) -> None:
        super()._fail(reason)
        if hasattr(self, "step307_runtime_flush_count"):
            self._flush_policy_runtime(1)

    def _advance(self) -> None:
        previous_state = self.state
        super()._advance()
        if previous_state == "force_insert_new":
            self._flush_policy_runtime(0)


v1.base.BatterySwapController = Step307V5Controller


def main() -> int:
    return v1.main()


if __name__ == "__main__":
    raise SystemExit(main())
