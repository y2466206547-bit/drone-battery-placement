#!/usr/bin/env python3
"""Freeze v9 recovery of the v8 +0.8-mm visual support failure."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; O=ROOT/"results/step_30_7_development_protocol_v9.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if O.exists(): raise FileExistsError("Refusing overwrite")
 oldp=ROOT/"results/step_30_7_development_protocol_v8.json"; old=json.loads(oldp.read_text()); resultp=ROOT/"results/step_30_7_development_v8.json"; result=json.loads(resultp.read_text()); faultp=ROOT/"results/step_30_7_v8_fault_semantic_audit.json"; fault=json.loads(faultp.read_text())
 failed=[x for x in result["runs"] if x["condition_id"]=="positive_y_heavy_low_friction"]
 if len(failed)!=2 or any(x["policy_summary"]["policy_decision_count"]!=0 for x in failed) or not fault["passed"]: raise RuntimeError("v9 recovery boundary invalid")
 controller=ROOT/"steps/step_30_7_visual_force_compliance_integration_v9.py"; runner=ROOT/"tools/run_step_30_7_development_matrix_v9.py"; cases=[]
 for row in old["cases"]:
  if row["condition_id"]=="positive_y_heavy_low_friction": cases.append({**row,"case_id":row["case_id"].replace("step30_7_v8_","step30_7_v9_")})
 payload=dict(old); payload.update({"schema":"step_30_7_development_protocol_v9","status":"frozen_before_two_case_visual_support_recovery","v8_protocol_path":oldp.relative_to(ROOT).as_posix(),"v8_protocol_sha256":sha(oldp),"v8_result_path":resultp.relative_to(ROOT).as_posix(),"v8_result_sha256":sha(resultp),"v8_fault_semantic_audit_path":faultp.relative_to(ROOT).as_posix(),"v8_fault_semantic_audit_sha256":sha(faultp),"bounded_change":"old_battery_visual_raw_y_support_limit_0p50_to_0p75_mm_only","old_raw_y_limit_mm":0.50,"new_raw_y_limit_mm":0.75,"unchanged_visual_final_component_limit_mm":1.5,"unchanged_visual_final_norm_limit_mm":2.0,"controller":{"path":controller.relative_to(ROOT).as_posix(),"sha256":sha(controller)},"runner":{"path":runner.relative_to(ROOT).as_posix(),"sha256":sha(runner)},"cases":cases,"step30_6_shared_sealed_accessed_for_tuning":False,"next_stop":"complete_two_case_v9_then_build_composite_step30_7_evidence"})
 O.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n"); print("STEP_30_7_DEVELOPMENT_PROTOCOL_V9: FROZEN (0.75-mm visual Y support; 2 runs)"); return 0
if __name__=="__main__": raise SystemExit(main())
