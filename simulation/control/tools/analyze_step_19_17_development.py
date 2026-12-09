#!/usr/bin/env python3
"""Read-only analysis of Step19.17 development."""

import hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; P=ROOT/"results/step_19_17_development_protocol.json"; M=ROOT/"results/step_19_17_development_matrix.json"; O=ROOT/"results/step_19_17_development_analysis.json"
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if O.exists(): raise FileExistsError("refuse overwrite")
    p=json.loads(P.read_text()); m=json.loads(M.read_text()); rows=m["runs"]; cand=[r for r in rows if r["physical_system"]=="step19_17_candidate_r2"]; contacts=[c for r in cand for c in r["contacts"]]
    checks={"protocol_hash":m["protocol_sha256"]==h(P),"complete_9":len(rows)==9 and m["complete"],"candidate_6":len(cand)==6,"candidate_success":all(r["result"]=="SUCCESS" for r in cand),"candidate_valid":all(r["valid_run"] for r in cand),"candidate_safe":all(r["safe"] for r in cand),"slip_at_most_2mm":all(float(r["metrics"]["max_grasp_slip_mm"])<=2 for r in cand),"contact_gap_at_most_020mm":len(contacts)==12 and all(abs(c["signed_total_aperture_gap_mm"])<=.20 for c in contacts),"no_latch_timeout":all("release_latch' timed out" not in r["result"] for r in cand),"no_guide_crossing":all("guide boundary" not in r["result"] for r in cand),"console_hashes":all(h(ROOT/r["console_log"])==r["console_sha256"] for r in rows),"prior_confirmation_unchanged":next(x["sha256"] for x in p["frozen_inputs"] if x["path"]=="results/step_30_9r2_confirmation_matrix.json")==h(ROOT/"results/step_30_9r2_confirmation_matrix.json")}
    passed=all(checks.values()); result={"schema":"step_19_17_development_analysis_v1","date":"2026-08-25","passed":passed,"checks":checks,"aggregate":m["aggregate"],"decision":{"development_accepted":passed,"ready_for_gui_review":passed,"independent_confirmation_executed":False,"step30_complete":False}}
    O.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n"); print(f"STEP_19_17_ANALYSIS: {'PASS' if passed else 'FAIL'} ({sum(checks.values())}/{len(checks)})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
