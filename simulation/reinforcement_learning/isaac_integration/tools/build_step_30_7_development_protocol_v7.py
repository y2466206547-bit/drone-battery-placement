#!/usr/bin/env python3
"""Freeze Step-30.7 v7 after the v6 orientation-frame diagnosis."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUTPUT=ROOT/"results/step_30_7_development_protocol_v7.json"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if OUTPUT.exists(): raise FileExistsError("Refusing overwrite")
    previous_path=ROOT/"results/step_30_7_development_protocol_v6.json"; previous=json.loads(previous_path.read_text())
    failure_path=ROOT/"results/step_30_7_v6_orientation_frame_failure.json"; failure=json.loads(failure_path.read_text())
    if failure["learned_authority_fraction"]!=0.0 or failure["physical_unsafe_event_count"]!=0: raise RuntimeError("v7 boundary invalid")
    controller=ROOT/"steps/step_30_7_visual_force_compliance_integration_v7.py"; runner=ROOT/"tools/run_step_30_7_development_matrix_v7.py"
    payload=dict(previous); payload.update({
      "schema":"step_30_7_development_protocol_v7","status":"frozen_after_v6_orientation_frame_failure_before_v7_execution",
      "v6_protocol_path":previous_path.relative_to(ROOT).as_posix(),"v6_protocol_sha256":sha(previous_path),
      "v6_orientation_failure_path":failure_path.relative_to(ROOT).as_posix(),"v6_orientation_failure_sha256":sha(failure_path),
      "step30_6_shared_sealed_accessed_for_tuning":False,
      "bounded_change":"orientation_zero_world_identity_to_frozen_precontact_fk_flange_reference",
      "controller":{"path":controller.relative_to(ROOT).as_posix(),"sha256":sha(controller)},
      "runner":{"path":runner.relative_to(ROOT).as_posix(),"sha256":sha(runner)},
      "next_stop":"rerun_only_nominal_pair_then_review_before_remaining_v7_matrix"})
    payload["cases"]=[{**row,"case_id":row["case_id"].replace("step30_7_v6_","step30_7_v7_")} for row in previous["cases"]]
    OUTPUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V7: FROZEN (orientation reference only)"); return 0
if __name__=="__main__": raise SystemExit(main())
