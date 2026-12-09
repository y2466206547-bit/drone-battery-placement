#!/usr/bin/env python3
"""Audit Step-30.7 v7 before execution."""
from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROTOCOL=ROOT/"results/step_30_7_development_protocol_v7.json"; OUTPUT=ROOT/"results/step_30_7_development_protocol_v7_audit.json"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if OUTPUT.exists(): raise FileExistsError("Refusing overwrite")
    p=json.loads(PROTOCOL.read_text()); old=json.loads((ROOT/p["v6_protocol_path"]).read_text()); f=json.loads((ROOT/p["v6_orientation_failure_path"]).read_text()); checks=[]
    def c(n,v): checks.append({"name":n,"passed":bool(v)})
    c("schema",p["schema"]=="step_30_7_development_protocol_v7"); c("status",p["status"]=="frozen_after_v6_orientation_frame_failure_before_v7_execution")
    c("v6_hash",sha(ROOT/p["v6_protocol_path"])==p["v6_protocol_sha256"]); c("failure_hash",sha(ROOT/p["v6_orientation_failure_path"])==p["v6_orientation_failure_sha256"])
    c("v6_success_safe",f["analytic_success"] and f["learned_task_success"] and f["physical_unsafe_event_count"]==0); c("v6_zero_authority",f["learned_authority_fraction"]==0.0)
    c("bounded",p["bounded_change"]=="orientation_zero_world_identity_to_frozen_precontact_fk_flange_reference"); c("sealed_not_tuned",p["step30_6_shared_sealed_accessed_for_tuning"] is False)
    for key in ("policy","vision","observation_contract","action_contract","safety","v1_acceptance","grasp_transform_calibration_path","grasp_transform_calibration_sha256"): c("same_"+key,p[key]==old[key])
    c("same_cases",[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in p["cases"]]==[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in old["cases"]])
    for sec in ("controller","runner"):
      path=ROOT/p[sec]["path"]; c(sec+"_hash",path.is_file() and sha(path)==p[sec]["sha256"])
      try: ast.parse(path.read_text(),filename=str(path)); ok=True
      except SyntaxError: ok=False
      c(sec+"_syntax",ok)
    c("result_absent",not (ROOT/"results/step_30_7_development_v7.json").exists()); c("raw_absent",not (ROOT/"results/step_30_7_development_raw_v7").exists())
    passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_development_protocol_v7_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"protocol_sha256":sha(PROTOCOL),"checks":checks}; OUTPUT.write_text(json.dumps(out,indent=2)+"\n")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V7_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
