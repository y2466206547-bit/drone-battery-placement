#!/usr/bin/env python3
"""Launch the revised-v2 wider matrix with the direct-launch-safe candidate v3."""

from __future__ import annotations

from pathlib import Path

import run_step_28_4_revised_wider_development as runner


ROOT = Path(__file__).resolve().parents[1]
runner.CANDIDATE = ROOT / "steps/experiments/step_28_4_reliability_candidate_v3.py"
runner.PROTOCOL = ROOT / "results/step_28_4_revised_wider_development_protocol_v2.json"
runner.AUDIT = ROOT / "results/step_28_4_revised_wider_development_protocol_audit_v2.json"
runner.RAW_ROOT = ROOT / "results/development_archive/step_28_4_revised_wider_development_v2_raw"
runner.SUMMARY = ROOT / "results/step_28_4_revised_wider_development_validation_v2.json"


if __name__ == "__main__":
    raise SystemExit(runner.main())
