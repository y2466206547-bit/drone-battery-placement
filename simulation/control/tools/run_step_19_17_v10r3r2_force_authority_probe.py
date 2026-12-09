#!/usr/bin/env python3
"""Run frozen R3-R2 fresh cases with the proven GPU preflight."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import run_step_19_17_v10r3r1_force_authority_probe as environment  # noqa: E402


environment.base.PROTOCOL = ROOT / "results/step_19_17_v10r3r2_force_authority_protocol.json"
environment.base.AUDIT = ROOT / "results/step_19_17_v10r3r2_force_authority_protocol_audit.json"
environment.base.MARKER = ROOT / "results/step_19_17_v10r3r2_force_authority_execution_marker.json"
environment.base.RAW = ROOT / "results/step_19_17_v10r3r2_force_authority_raw"
environment.base.SUMMARY = ROOT / "results/step_19_17_v10r3r2_force_authority_matrix.json"
environment.PREFLIGHT = ROOT / "results/step_19_17_v10r3r2_gpu_preflight.json"


if __name__ == "__main__":
    raise SystemExit(environment.main())
