#!/usr/bin/env python3
"""Audit Step-30.7 v9 before its two recovery runs."""
from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/"results/step_30_7_development_protocol_v9.json"; O=ROOT/"results/step_30_7_development_protocol_v9_audit.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if O.exists(): raise FileExistsError("Refusing overwrite")
 p=json.loads(P.read_text()); old=json.loads((ROOT/p["v8_protocol_path"]).read_text()); result=json.loads((ROOT/p["v8_result_path"]).read_text()); fault=json.loads((ROOT/p["v8_fault_semantic_audit_path"]).read_text()); checks=[]
 def c(n,v): checks.append({"name":n,"passed":bool(v)})
 c("schema",p["schema"]=="step_30_7_development_protocol_v9"); c("frozen",p["status"]=="frozen_before_two_case_visual_support_recovery"); c("old_hash",sha(ROOT/p["v8_protocol_path"])==p["v8_protocol_sha256"]); c("result_hash",sha(ROOT/p["v8_result_path"])==p["v8_result_sha256"]); c("fault_hash",sha(ROOT/p["v8_fault_semantic_audit_path"])==p["v8_fault_semantic_audit_sha256"]); c("faults_pass",fault["passed"] is True); c("v8_complete_unsafe_zero",result["complete"] is True and result["aggregate"]["unsafe_run_count"]==0); c("two_cases",len(p["cases"])==2 and {x["arm"] for x in p["cases"]}=={"analytic","learned"}); c("same_failed_condition",{x["condition_id"] for x in p["cases"]}=={"positive_y_heavy_low_friction"}); c("bounded",p["old_raw_y_limit_mm"]==.5 and p["new_raw_y_limit_mm"]==.75 and p["unchanged_visual_final_component_limit_mm"]==1.5 and p["unchanged_visual_final_norm_limit_mm"]==2.0); c("sealed_closed",p["step30_6_shared_sealed_accessed_for_tuning"] is False)
 for key in ("policy","vision","observation_contract","action_contract","safety","v1_acceptance","grasp_transform_calibration_path","grasp_transform_calibration_sha256"): c("same_"+key,p[key]==old[key])
 for sec in ("controller","runner"):
  path=ROOT/p[sec]["path"]; c(sec+"_hash",sha(path)==p[sec]["sha256"])
  try: ast.parse(path.read_text()); ok=True
  except SyntaxError: ok=False
  c(sec+"_syntax",ok)
 c("result_absent",not (ROOT/"results/step_30_7_development_v9.json").exists()); c("raw_absent",not (ROOT/"results/step_30_7_development_raw_v9").exists())
 passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_development_protocol_v9_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"protocol_sha256":sha(P),"checks":checks}; O.write_text(json.dumps(out,indent=2)+"\n"); print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V9_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
