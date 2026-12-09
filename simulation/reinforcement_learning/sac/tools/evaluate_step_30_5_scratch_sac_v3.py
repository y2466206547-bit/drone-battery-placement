#!/usr/bin/env python3
"""Run the independent Step-30.5 evaluator against v3 artifacts."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.evaluate_step_30_5_scratch_sac_v2 as base  # noqa: E402


def main() -> int:
    base.PROTOCOL = ROOT / "results/step_30_5_training_protocol_v3.json"
    base.TRAINING = ROOT / "results/step_30_5_training_v3.json"
    base.OUTPUT = ROOT / "results/step_30_5_evaluation_v3.json"
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
