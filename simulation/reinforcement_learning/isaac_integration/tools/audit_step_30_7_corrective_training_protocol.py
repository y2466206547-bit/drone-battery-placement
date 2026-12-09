#!/usr/bin/env python3
"""Audit the frozen Step-30.7 corrective training protocol."""
from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/"results/step_30_7_corrective_training_protocol_v1.json"; O=ROOT/"results/step_30_7_corrective_training_protocol_v1_audit.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if O.exists(): raise FileExistsError("Refusing overwrite")
 p=json.loads(P.read_text()); checks=[]
 def c(n,v): checks.append({"name":n,"passed":bool(v)})
 c("schema",p["schema"]=="step_30_7_corrective_training_protocol_v1"); c("frozen",p["status"]=="frozen_before_training"); c("three_candidates",p["training"]["candidate_epochs"]==[5,20,80]); c("mean_only",p["training"]["trainable"]=="actor_mean_head_only"); c("sealed_closed",p["step30_6_shared_sealed_accessed_for_training_selection"] is False); c("authority_gate",p["selection"]["minimum_development_authority"]==.8); c("success_gate",p["selection"]["minimum_development_success"]==30); c("speed_gate",p["selection"]["minimum_precontact_median_speed_scale"]==.75)
 for key in ("source_model","deployment_runtime","v7_failure","demonstrations","calibration","trainer"): c(key+"_hash",sha(ROOT/p[key]["path"])==p[key]["sha256"])
 try: ast.parse((ROOT/p["trainer"]["path"]).read_text()); ok=True
 except SyntaxError: ok=False
 c("trainer_syntax",ok); c("output_absent",not (ROOT/"results/step_30_7_corrective_training_v1.json").exists()); c("models_absent",not (ROOT/"results/step_30_7_corrective_actor_candidates_v1").exists())
 passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_corrective_training_protocol_v1_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"protocol_sha256":sha(P),"checks":checks}; O.write_text(json.dumps(out,indent=2)+"\n"); print(f"STEP_30_7_CORRECTIVE_TRAINING_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
