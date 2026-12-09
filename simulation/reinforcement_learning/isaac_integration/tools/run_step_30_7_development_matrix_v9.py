#!/usr/bin/env python3
"""Run the frozen two-case Step-30.7 v9 visual-support recovery."""
from __future__ import annotations
from pathlib import Path
import run_step_30_7_development_matrix as v1
ROOT=Path(__file__).resolve().parents[1]; v1.CONTROLLER=ROOT/"steps/step_30_7_visual_force_compliance_integration_v9.py"; v1.POLICY_MODEL=ROOT/"results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt"; v1.PROTOCOL=ROOT/"results/step_30_7_development_protocol_v9.json"; v1.AUDIT=ROOT/"results/step_30_7_development_protocol_v9_audit.json"; v1.RAW=ROOT/"results/step_30_7_development_raw_v9"; v1.SUMMARY=ROOT/"results/step_30_7_development_v9.json"; v1.__file__=str(Path(__file__).resolve())
if __name__=="__main__": raise SystemExit(v1.main())
