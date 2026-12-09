#!/usr/bin/env python3
"""Step19.17-v8 causal arm: run frozen v7 with neutral old-grasp biases."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_19_17_v7_entry_anchor_slow_axial_reliability as v7  # noqa: E402


v7.base.OLD_GRASP_MECHANICAL_Y_BIAS = 0.0
v7.base.OLD_GRASP_MECHANICAL_ROLL_BIAS = 0.0


def main() -> int:
    print(
        "STEP19_17_V8_NEUTRAL_GRASP_BIAS: mechanical_y_bias_mm=0.000, "
        "mechanical_roll_bias_deg=0.000, frozen_v7_controller=True, "
        "safety_threshold_change=False, learning_change=False, attachment=False"
    )
    return v7.main()


if __name__ == "__main__":
    raise SystemExit(main())
