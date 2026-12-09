#!/usr/bin/env python3
"""Audit the frozen Step19.17-v7 candidate probe."""

from __future__ import annotations
import ast, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; PROTOCOL=ROOT/"results/step_19_17_v7_probe_protocol.json"; OUTPUT=ROOT/"results/step_19_17_v7_probe_protocol_audit.json"
def sha256(p: Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def main()->int:
    if OUTPUT.exists():raise FileExistsError("Refusing to overwrite v7 probe audit")
    p=json.loads(PROTOCOL.read_text()); cases=p["cases"]; checks=[]
    def check(n,v):checks.append({"name":n,"passed":bool(v)})
    prior={192200,192210,192211,192212}
    for rel in ("results/step_19_17_development_protocol.json","results/step_19_17_v2_development_protocol.json","results/step_19_17_v3_development_protocol.json","results/step_19_17_v4_development_protocol.json","results/step_19_17_v5_development_protocol.json"):prior.update(r["seed"] for r in json.loads((ROOT/rel).read_text())["cases"])
    v=p["candidate"]; check("schema",p["schema"]=="step_19_17_v7_probe_protocol_v1"); check("counts",len(cases)==3); check("candidate_analytic",all(r["physical_system"]=="step19_17_v7_candidate_r2" and r["arm"]=="analytic" for r in cases)); check("fresh",{r["seed"] for r in cases}=={192220,192221,192222} and {r["seed"] for r in cases}.isdisjoint(prior)); check("diagnosis",json.loads((ROOT/"results/step_19_17_v6_probe_livelock_diagnosis_v2.json").read_text())["passed"] is True); check("control_audit",json.loads((ROOT/"results/step_19_17_v7_entry_anchor_audit.json").read_text())["passed"] is True); check("anchor",v["entry_measured_battery_y_anchor"] is True); check("bounds",v["extract_ik_position_tolerance_mm"]==0.01 and v["maximum_absolute_bias_mm"]==0.30 and v["active_axial_step_mm"]==0.08); check("boundaries",v["hard_safety_threshold_change"] is False and v["true_bay_or_clearance_control"] is False and v["attachment"] is False)
    for row in p["frozen_inputs"]+p["frozen_sources"]:
        path=ROOT/row["path"]; check(f"exists:{row['path']}",path.is_file()); check(f"size:{row['path']}",path.is_file() and path.stat().st_size==row["bytes"]); check(f"hash:{row['path']}",path.is_file() and sha256(path)==row["sha256"])
        if row["path"].endswith(".py"):
            try:ast.parse(path.read_text()); syntax=True
            except SyntaxError:syntax=False
            check(f"syntax:{row['path']}",syntax)
    for rel in p["outputs"].values():check(f"absent:{rel}",not (ROOT/rel).exists())
    passed=all(r["passed"] for r in checks); result={"schema":"step_19_17_v7_probe_protocol_audit_v1","date":"2026-08-25","passed":passed,"passed_count":sum(r["passed"] for r in checks),"check_count":len(checks),"protocol_sha256":sha256(PROTOCOL),"checks":checks}; OUTPUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n"); print(f"STEP_19_17_V7_PROBE_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})"); return 0 if passed else 1
if __name__=="__main__":raise SystemExit(main())
