#!/usr/bin/env python3
"""Step-28.4 candidate v3: v2 dense consensus with direct-launch path fix."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import step_28_4_wrist_old_battery_dense_consensus_v2 as dense_v2  # noqa: E402


sys.modules["tools.step_28_4_wrist_old_battery_dense_consensus"] = dense_v2
runpy.run_path(
    Path(__file__).with_name("step_28_4_reliability_candidate.py"),
    run_name="__main__",
)
