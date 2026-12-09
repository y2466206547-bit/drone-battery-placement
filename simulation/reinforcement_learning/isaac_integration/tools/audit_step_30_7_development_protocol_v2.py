#!/usr/bin/env python3
"""Audit the bounded Step-30.7 v2 protocol before execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_7_development_protocol_v2.json"
OUTPUT = ROOT / "results/step_30_7_development_protocol_v2_audit.json"


def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step30.7 v2 audit")
    p=json.loads(PROTOCOL.read_text()); v1=json.loads((ROOT/p["v1_protocol_path"]).read_text()); failure=json.loads((ROOT/p["v1_startup_failure_path"]).read_text()); checks=[]
    def check(name,value): checks.append({"name":name,"passed":bool(value)})
    check("schema",p["schema"]=="step_30_7_development_protocol_v2")
    check("status",p["status"]=="frozen_after_v1_startup_failure_before_v2_execution")
    check("v1_hash",sha256(ROOT/p["v1_protocol_path"])==p["v1_protocol_sha256"])
    check("failure_hash",sha256(ROOT/p["v1_startup_failure_path"])==p["v1_startup_failure_sha256"])
    check("zero_physics",failure["physics_run_count"]==p["v1_physics_run_count"]==0)
    check("bounded",p["bounded_change"]=="project_root_sys_path_bootstrap_only")
    check("same_conditions",[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in p["cases"]]==[(x["condition_id"],x["arm"],x["fault"],x["arguments"]) for x in v1["cases"]])
    check("same_policy",p["policy"]==v1["policy"])
    check("same_observation",p["observation_contract"]==v1["observation_contract"])
    check("same_action",p["action_contract"]==v1["action_contract"])
    check("same_safety",p["safety"]==v1["safety"])
    check("same_acceptance",p["v1_acceptance"]==v1["v1_acceptance"])
    for section in ("controller","runner"):
        path=ROOT/p[section]["path"]
        check(f"{section}_hash",path.is_file() and sha256(path)==p[section]["sha256"])
        try: ast.parse(path.read_text(),filename=str(path)); syntax=True
        except SyntaxError: syntax=False
        check(f"{section}_syntax",syntax)
    check("v1_launcher_preserved",sha256(ROOT/failure["frozen_v1_launcher_path"])==failure["frozen_v1_launcher_sha256"])
    check("result_absent",not (ROOT/"results/step_30_7_development_v2.json").exists())
    check("raw_absent",not (ROOT/"results/step_30_7_development_raw_v2").exists())
    passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_development_protocol_v2_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"protocol_sha256":sha256(PROTOCOL),"checks":checks}
    OUTPUT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V2_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__=="__main__": raise SystemExit(main())
