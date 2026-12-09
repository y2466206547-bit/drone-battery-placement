#!/usr/bin/env python3
"""Step-28.4 reliability candidate v2 with the existing route frame 0250 enabled."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys

from tools import step_28_4_wrist_old_battery_dense_consensus_v2 as dense_v2


# The frozen full controller remains a separately hashed dependency.  Replace
# only its dense-consensus import for this process; no controller state,
# trajectory or safety constant is altered by this thin source lock.
sys.modules["tools.step_28_4_wrist_old_battery_dense_consensus"] = dense_v2
runpy.run_path(
    Path(__file__).with_name("step_28_4_reliability_candidate.py"),
    run_name="__main__",
)
