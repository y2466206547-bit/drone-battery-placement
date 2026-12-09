#!/usr/bin/env python3
"""Correctly audit v8 fault semantics without changing frozen raw results."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; SOURCE=ROOT/"results/step_30_7_development_v8.json"; OUTPUT=ROOT/"results/step_30_7_v8_fault_semantic_audit.json"
EXPECTED={"stale_visual_observation":"stale_visual_observation","nonfinite_visual_observation":"nonfinite_sensor_or_policy_input","out_of_range_calibration":"visual_uncertainty_ood","contradictory_visual_force":"contradictory_visual_estimate"}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUTPUT.exists(): raise FileExistsError("Refusing overwrite")
 source=json.loads(SOURCE.read_text()); rows=[x for x in source["runs"] if x["condition_class"]=="fault"]; checks=[]; audited=[]
 def c(n,v): checks.append({"name":n,"passed":bool(v)})
 c("four_faults",len(rows)==4); c("v8_complete",source["complete"] is True); c("v8_original_negative_preserved",source["accepted"] is False)
 for row in rows:
  reason=EXPECTED[row["fault"]]; policy=json.loads((ROOT/row["policy"]["path"]).read_text()); expected=f"FAILED - Step30.7 pre-contact sensor gate rejected learned insertion: {reason}"
  local={"result_semantic_failure":row["result"]==expected,"controller_failed_closed":policy["controller_failed"] is True,"one_decision":policy["policy_decision_count"]==1,"zero_learned_authority":policy["learned_decision_count"]==0 and policy["learned_authority_fraction"]==0.0,"canonical_fallback":policy["fallback_reasons"]=={reason:1},"one_shield_intervention":policy["shield_intervention_count"]==1,"truth_isolated":policy["policy_input_truth_accessed"] is False,"safe":row["safe"] is True,"six_forbidden_contacts_zero":row["gates"]["six_forbidden_contacts_zero"] is True,"zero_force_before_contact":policy["maximum_axial_force_n"]==0.0 and policy["maximum_lateral_force_n"]==0.0}
  for name,value in local.items(): c(row["case_id"]+"_"+name,value)
  audited.append({"case_id":row["case_id"],"injected_fault":row["fault"],"canonical_rejection_reason":reason,"process_return_code":row["return_code"],"process_return_code_anomaly":row["return_code"]==0,"semantic_contract_passed":all(local.values()),"checks":local})
 passed=all(x["passed"] for x in checks); out={"schema":"step_30_7_v8_fault_semantic_audit","date":"2026-08-23","passed":passed,"passed_count":sum(x["passed"] for x in checks),"check_count":len(checks),"source_path":SOURCE.relative_to(ROOT).as_posix(),"source_sha256":sha(SOURCE),"original_result_preserved":True,"correction_scope":"canonical_fault_reason_mapping_and_semantic_failure_evidence_only","claim_boundary":"does_not_change_process_exit_codes_or_supported_condition_failures","audited_faults":audited,"checks":checks}; OUTPUT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n"); print(f"STEP_30_7_V8_FAULT_SEMANTIC_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
