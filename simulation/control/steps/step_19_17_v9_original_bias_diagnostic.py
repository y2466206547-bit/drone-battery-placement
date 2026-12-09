#!/usr/bin/env python3
"""Step19.17-v9 arm: original Y and roll biases."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v9_factorized_diagnostic as diagnostic  # noqa: E402

diagnostic.v7.base.OLD_GRASP_MECHANICAL_Y_BIAS = -0.003
diagnostic.v7.base.OLD_GRASP_MECHANICAL_ROLL_BIAS = -0.007853981633974483

if __name__ == "__main__":
    raise SystemExit(diagnostic.main("original", -0.003, -0.007853981633974483))
