#!/usr/bin/env python3
"""Audit Step-30.7 v8 before execution."""
from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/"results/step_30_7_development_protocol_v8.json"; O=ROOT/"results/step_30_7_development_protocol_v8_audit.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if O.exists(): raise FileExistsError("Refusing overwrite")
 p=json.loads(P.read_text()); old=json.loads((ROOT/p["v7_protocol_path"]).read_text()); training=json.loads((ROOT/p["corrective_training_path"]).read_text()); checks=[]
 def c(n,v): checks.append({"name":n,"passed":bool(v)})
 c("schema",p["schema"]=="step_30_7_development_protocol_v8"); c("frozen",p["status"]=="frozen_after_deployment_corrective_training_before_v8_execution"); c("old_hash",sha(ROOT/p["v7_protocol_path"])==p["v7_protocol_sha256"]); c("training_hash",sha(ROOT/p["corrective_training_path"])==p["corrective_training_sha256"]); c("training_accepted",training["accepted"] and training["selected_candidate"]["epochs"]==20); c("model_hash",sha(ROOT/p["policy"]["model_path"])==p["policy"]["model_sha256"]==training["selected_candidate"]["model_sha256"]); c("bounded",p["bounded_change"]=="policy_model_only_selected_by_frozen_corrective_training_rule"); c("sealed_closed",p["step30_6_shared_sealed_accessed_for_tuning"] is False)
 for key in ("controller","vision","observation_contract","action_contract","safety","v1_acceptance","grasp_transform_calibration_path","grasp_transform_calibration_sha256"): c("same_"+key,p[key]==old[key])
 c("same_cases",[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in p["cases"]]==[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in old["cases"]])
 path=ROOT/p["runner"]["path"]; c("runner_hash",sha(path)==p["runner"]["sha256"])
 try: ast.parse(path.read_text()); ok=True
 except SyntaxError: ok=False
 c("runner_syntax",ok); c("result_absent",not (ROOT/"results/step_30_7_development_v8.json").exists()); c("raw_absent",not (ROOT/"results/step_30_7_development_raw_v8").exists())
 passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_development_protocol_v8_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"protocol_sha256":sha(P),"checks":checks}; O.write_text(json.dumps(out,indent=2)+"\n"); print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V8_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
