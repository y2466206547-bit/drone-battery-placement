#!/usr/bin/env python3
"""Audit Step-30.7 v3 before execution."""
from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROTOCOL=ROOT/"results/step_30_7_development_protocol_v3.json"; OUTPUT=ROOT/"results/step_30_7_development_protocol_v3_audit.json"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if OUTPUT.exists(): raise FileExistsError("Refusing overwrite")
    p=json.loads(PROTOCOL.read_text()); v2=json.loads((ROOT/p["v2_protocol_path"]).read_text()); f=json.loads((ROOT/p["v2_preexecution_failure_path"]).read_text()); checks=[]
    def c(n,v): checks.append({"name":n,"passed":bool(v)})
    c("schema",p["schema"]=="step_30_7_development_protocol_v3"); c("status",p["status"]=="frozen_after_v2_preexecution_failure_before_v3_execution")
    c("v2_hash",sha(ROOT/p["v2_protocol_path"])==p["v2_protocol_sha256"]); c("failure_hash",sha(ROOT/p["v2_preexecution_failure_path"])==p["v2_preexecution_failure_sha256"])
    c("zero_physics",f["physics_run_count"]==p["v2_physics_run_count"]==0); c("no_v2_raw",f["raw_directory_created"] is False)
    c("bounded",p["bounded_change"]=="runner_entrypoint_hash_provenance_only")
    for key in ("controller","policy","vision","observation_contract","action_contract","safety","v1_acceptance"): c(f"same_{key}",p[key]==v2[key])
    c("same_cases",[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in p["cases"]]==[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in v2["cases"]])
    for sec in ("controller","runner"):
        path=ROOT/p[sec]["path"]; c(f"{sec}_hash",path.is_file() and sha(path)==p[sec]["sha256"])
        try: ast.parse(path.read_text(),filename=str(path)); ok=True
        except SyntaxError: ok=False
        c(f"{sec}_syntax",ok)
    c("result_absent",not (ROOT/"results/step_30_7_development_v3.json").exists()); c("raw_absent",not (ROOT/"results/step_30_7_development_raw_v3").exists())
    passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_development_protocol_v3_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"protocol_sha256":sha(PROTOCOL),"checks":checks}; OUTPUT.write_text(json.dumps(out,indent=2)+"\n")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V3_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
