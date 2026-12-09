#!/usr/bin/env python3
"""Step-30.7 v6: match FK velocity and orientation observation semantics."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration_v5 as v5  # noqa: E402


class Step307V6Controller(v5.Step307V5Controller):
    """Correct the two v5 policy-observation time/pose semantics."""

    def _policy_observation(self) -> tuple[np.ndarray, dict[str, float]]:
        observation, diagnostics = super()._policy_observation()
        # v5's inherited estimator updates once per held policy action (six
        # 60-Hz physics frames), so its per-frame velocity was sixfold high.
        observation[8:11] /= float(v5.v1.POLICY_HOLD_FRAMES)

        _, _, flange_orientation = self._estimated_battery_from_fk()
        current = np.asarray(flange_orientation, dtype=np.float64)
        current /= np.linalg.norm(current)
        if current[0] < 0.0:
            current = -current
        target_minus_current = v5.v1.base.quaternion_conjugate(current)
        insertion_axis_error = 2.0 * math.atan2(
            float(target_minus_current[1]), float(target_minus_current[0])
        )
        insertion_axis_error = (insertion_axis_error + math.pi) % (2.0 * math.pi) - math.pi
        observation[7] = float(insertion_axis_error)
        diagnostics.update({
            "policy_velocity_dt_s": float(
                v5.v1.POLICY_HOLD_FRAMES * v5.v1.base.AXIAL_ADMITTANCE_DT
            ),
            "fk_target_minus_tool_insertion_axis_error_rad": float(
                insertion_axis_error
            )
        })
        return observation, diagnostics

    def _flush_policy_runtime(self, return_code: int = 1) -> None:
        super()._flush_policy_runtime(return_code)
        output = v5.v1.STEP_ARGS.policy_log
        if not output.is_absolute():
            output = ROOT / output
        payload = __import__("json").loads(output.read_text(encoding="utf-8"))
        payload.update({
            "schema": "step_30_7_visual_force_compliance_runtime_v6",
            "velocity_observation_dt_s": float(
                v5.v1.POLICY_HOLD_FRAMES * v5.v1.base.AXIAL_ADMITTANCE_DT
            ),
            "orientation_observation": "FK_target_minus_tool_rotation_about_insertion_axis"
        })
        temporary = output.with_suffix(output.suffix + ".v6tmp")
        temporary.write_text(
            __import__("json").dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8"
        )
        temporary.replace(output)


v5.v1.base.BatterySwapController = Step307V6Controller


def main() -> int:
    return v5.main()


if __name__ == "__main__":
    raise SystemExit(main())
