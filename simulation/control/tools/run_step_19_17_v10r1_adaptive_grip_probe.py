#!/usr/bin/env python3
"""Run v10-R1 fresh rows while preserving the frozen v10 evaluator."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import run_step_19_17_v10_adaptive_grip_probe as base  # noqa: E402


base.PROTOCOL = ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_protocol.json"
base.AUDIT = ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_protocol_audit.json"
base.MARKER = ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_execution_marker.json"
base.RAW = ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_raw"
base.SUMMARY = ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_matrix.json"


if __name__ == "__main__":
    raise SystemExit(base.main())

