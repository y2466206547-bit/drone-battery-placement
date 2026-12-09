#!/usr/bin/env python3
"""Audit the completed Step-30.6 one-shot paired sealed stop point."""

from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    m=json.loads((ROOT/"results/step_30_6_manifest.json").read_text()); checks=0
    def require(value,message):
        nonlocal checks; checks+=1
        if not value: raise AssertionError(message)
    require(m["schema"]=="step_30_6_sealed_manifest_v2","schema")
    require(m["status"]=="complete_one_shot_shared_sealed_pending_user_review","status")
    require(m["step_30_6_training_complete"] is True,"training")
    require(m["step_30_6_shared_sealed_complete"] is True,"sealed incomplete")
    require(m["shared_sealed_conditions_executed"] is True,"sealed not recorded")
    require(m["shared_sealed_execution_count"]==1,"sealed count")
    require(m["shared_sealed_rerun_allowed"] is False,"rerun")
    require(m["next_stop"]=="user_review_before_step_30_7","stop")
    require(m["machine_results"]["selected_success_counts"]==[32]*5,"success")
    require(m["machine_results"]["median_paired_decision_reduction_fraction"]>=.10,"reduction")
    require(m["machine_results"]["unsafe_event_count"]==0,"unsafe")
    marker=json.loads((ROOT/"results/step_30_5_30_6_shared_sealed_open_marker.json").read_text())
    analysis=json.loads((ROOT/"results/step_30_6_shared_sealed_analysis.json").read_text())
    audit=json.loads((ROOT/"results/step_30_6_shared_sealed_result_audit.json").read_text())
    require(marker["status"]=="opened_once_rerun_forbidden","open marker")
    require(audit["passed"] is True and audit["passed_count"]==audit["check_count"]==92,"sealed audit")
    require(analysis["success"]["reference_successes"]==189,"scratch sealed success")
    require(analysis["success"]["method_successes"]==187,"method sealed success")
    require(analysis["success"]["reliability_preserved_by_frozen_rule"] is False,"negative reliability lost")
    require(analysis["decision_efficiency"]["independent_efficiency_supported_by_frozen_rule"] is False,"negative efficiency lost")
    require(analysis["force"]["reference_unsafe_events"]==analysis["force"]["method_unsafe_events"]==0,"sealed unsafe")
    records=m["documents"]+m["artifacts"]+m["sources"]+m["frozen_inputs"]
    require(len({r["path"] for r in records})==len(records),"duplicates")
    for row in records:
        path=ROOT/row["path"]; require(path.is_file(),f"missing {path}"); require(path.stat().st_size==row["bytes"],f"size {path}"); require(sha(path)==row["sha256"],f"hash {path}")
    tokens={"README.md":["Step30.1–30.6","189/200","187/200"],"PROJECT_STATUS.md":["30.6实现与结果","92/92封存审计"],"PAPER_LOGIC.md":["Step30.6","p=0.8145","[-7,20]"],"RESEARCH_ROADMAP.md":["30.6共同sealed已完成","40634"],"steps/README.md":["rehearsal","92/92封存审计"],"project_documents/README.md":["naive LfD-init","scratch 189/200"]}
    for relative,values in tokens.items():
        text=(ROOT/relative).read_text()
        for value in values: require(value in text,f"{relative} missing {value}")
    print(f"STEP_30_6_CHECKPOINT_AUDIT: PASS ({checks} checks, {len(records)} hashes, sealed executed once, rerun forbidden)")
    return 0
if __name__=="__main__": raise SystemExit(main())
