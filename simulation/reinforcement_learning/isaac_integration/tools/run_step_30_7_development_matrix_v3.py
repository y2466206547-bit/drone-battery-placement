#!/usr/bin/env python3
"""Run Step-30.7 v3 with corrected entry-point hash provenance."""

from __future__ import annotations

from pathlib import Path

import run_step_30_7_development_matrix as v1


ROOT = Path(__file__).resolve().parents[1]
v1.CONTROLLER = ROOT / "steps/step_30_7_visual_force_compliance_integration_v2.py"
v1.PROTOCOL = ROOT / "results/step_30_7_development_protocol_v3.json"
v1.AUDIT = ROOT / "results/step_30_7_development_protocol_v3_audit.json"
v1.RAW = ROOT / "results/step_30_7_development_raw_v3"
v1.SUMMARY = ROOT / "results/step_30_7_development_v3.json"
v1.__file__ = str(Path(__file__).resolve())


if __name__ == "__main__":
    raise SystemExit(v1.main())
