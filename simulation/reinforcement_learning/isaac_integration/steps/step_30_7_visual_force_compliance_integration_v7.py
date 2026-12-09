#!/usr/bin/env python3
"""Step-30.7 v7: use the pre-contact FK flange orientation as policy zero."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration_v6 as v6  # noqa: E402


class Step307V7Controller(v6.Step307V6Controller):
    """Express insertion-axis attitude relative to the pre-contact FK pose."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.step307_flange_orientation_zero: np.ndarray | None = None

    def _policy_observation(self) -> tuple[np.ndarray, dict[str, float]]:
        observation, diagnostics = super()._policy_observation()
        _, _, current = self._estimated_battery_from_fk()
        current = np.asarray(current, dtype=np.float64)
        current /= np.linalg.norm(current)
        if self.step307_flange_orientation_zero is None:
            self.step307_flange_orientation_zero = current.copy()
        reference = self.step307_flange_orientation_zero
        target_minus_current = v6.v5.v1.base.quaternion_multiply(
            reference,
            v6.v5.v1.base.quaternion_conjugate(current)
        )
        target_minus_current /= np.linalg.norm(target_minus_current)
        if target_minus_current[0] < 0.0:
            target_minus_current = -target_minus_current
        insertion_axis_error = 2.0 * math.atan2(
            float(target_minus_current[1]), float(target_minus_current[0])
        )
        insertion_axis_error = (insertion_axis_error + math.pi) % (2.0 * math.pi) - math.pi
        observation[7] = float(insertion_axis_error)
        diagnostics["fk_precontact_relative_insertion_axis_error_rad"] = float(
            insertion_axis_error
        )
        return observation, diagnostics

    def _flush_policy_runtime(self, return_code: int = 1) -> None:
        super()._flush_policy_runtime(return_code)
        output = v6.v5.v1.STEP_ARGS.policy_log
        if not output.is_absolute():
            output = ROOT / output
        import json
        payload = json.loads(output.read_text(encoding="utf-8"))
        payload.update({
            "schema": "step_30_7_visual_force_compliance_runtime_v7",
            "orientation_observation": "FK_precontact_flange_zero_minus_current_about_insertion_axis",
            "precontact_flange_orientation_zero": (
                self.step307_flange_orientation_zero.tolist()
                if self.step307_flange_orientation_zero is not None else None
            )
        })
        temporary = output.with_suffix(output.suffix + ".v7tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8"
        )
        temporary.replace(output)


v6.v5.v1.base.BatterySwapController = Step307V7Controller


def main() -> int:
    return v6.main()


if __name__ == "__main__":
    raise SystemExit(main())
