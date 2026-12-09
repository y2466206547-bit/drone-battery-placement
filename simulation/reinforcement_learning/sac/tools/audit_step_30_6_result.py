#!/usr/bin/env python3
"""Audit Step-30.6 without opening the paired shared sealed set."""

from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"results/step_30_6_result_audit.json"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    scratch=json.loads((ROOT/"results/step_30_5_training_v4.json").read_text())
    naive=json.loads((ROOT/"results/step_30_6_training.json").read_text())
    main=json.loads((ROOT/"results/step_30_6_rehearsal_training.json").read_text())
    evaluation=json.loads((ROOT/"results/step_30_6_rehearsal_evaluation.json").read_text())
    analysis=json.loads((ROOT/"results/step_30_6_paired_analysis.json").read_text())
    checks=[]
    def check(name,value): checks.append({"name":name,"passed":bool(value)})
    check("scratch_accepted",scratch["accepted"]); check("naive_accepted",naive["accepted"]); check("rehearsal_accepted",main["accepted"])
    check("five_post_models",all(m["selected_environment_steps"]>0 for m in main["members"]))
    check("all_32",main["aggregate"]["selected_success_counts"]==[32]*5)
    check("median_reduction",main["aggregate"]["median_paired_decision_reduction_fraction"]>=.10)
    check("zero_unsafe",main["aggregate"]["unsafe_event_count"]==0)
    check("all_faults",all(m["selected_development"]["summary"]["fault_safe_handling_count"]==8 for m in main["members"]))
    check("all_force_safe",all(m["selected_development"]["summary"]["maximum_axial_force_n"]<30 for m in main["members"]))
    check("independent_eval",evaluation["passed"] and evaluation["passed_count"]==evaluation["check_count"]==33)
    check("paired_160",analysis["condition_model_pairs_per_arm"]==160)
    check("bootstrap_100k",analysis["bootstrap_draws"]==100000)
    check("sealed_closed",not scratch["sealed_conditions_executed"] and not naive["sealed_conditions_executed"] and not main["sealed_conditions_executed"] and not analysis["shared_sealed_conditions_executed"])
    check("no_open_marker",not (ROOT/"results/step_30_5_30_6_shared_sealed_open_marker.json").exists())
    for m in main["members"]: check(f"model_{m['seed']}",sha(ROOT/m["model_path"])==m["model_sha256"])
    passed=all(r["passed"] for r in checks)
    out={"schema":"step_30_6_result_audit_v1","passed":passed,"passed_count":sum(r["passed"] for r in checks),"check_count":len(checks),"checks":checks,"shared_sealed_conditions_executed":False}
    OUTPUT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(f"STEP_30_6_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']}, sealed closed)")
    return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
