#!/usr/bin/env python3
"""Audit the frozen Step31.7 read-only evidence contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTRACT = RESULTS / "step_31_7_paper_evidence_contract.json"
OUTPUT = RESULTS / "step_31_7_paper_evidence_contract_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.7 contract audit already exists")
    contract = json.loads(CONTRACT.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", contract["schema"] == "step_31_7_paper_evidence_contract_v1")
    check("status", contract["status"] == "frozen_read_only_evidence_package_contract")
    check("graduation_first", contract["purpose_priority"][0] == "master_graduation_and_thesis")
    check("conference_second", contract["purpose_priority"][1] == "conference_submission_before_end_of_2026")
    check("input_count", len(contract["frozen_inputs"]) == 15)
    check("source_count", len(contract["evidence_sources"]) == 8)
    check("read_only", "training_or_checkpoint_selection" in contract["forbidden_operations"] and "simulation_or_sealed_rerun" in contract["forbidden_operations"])
    check("no_step31_6", "step31_6_execution" in contract["forbidden_operations"] and contract["frozen_boundaries"]["step31_6_authorized"] is False)
    check("no_rerun", contract["frozen_boundaries"]["step31_5_rerun_allowed"] is False)
    check("no_execution", contract["frozen_boundaries"]["training_simulation_gui_video_executed_in_step31_7"] is False)
    check("demo_mechanism", contract["paper_positioning"]["primary_supported_mechanism"] == "demonstration_transition_critic_warm_start_and_replay")
    check("q_filter_boundary", contract["paper_positioning"]["q_filter_status"] == "evaluated_but_sealed_overall_advantage_not_supported")
    check("claims", len(contract["required_claims"]) == 7 and len(contract["prohibited_claims"]) == 7)
    check("user_gate", contract["frozen_boundaries"]["next_gate"].startswith("user_review"))
    for group in ["frozen_inputs", "evidence_sources"]:
        for row in contract[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])
    marker = json.loads((RESULTS / "step_31_5_execution_marker.json").read_text())
    sealed = json.loads((RESULTS / "step_31_5_sealed_analysis.json").read_text())
    check("sealed_marker_permanent", marker["status"] == "opened_once_rerun_permanently_forbidden")
    check("sealed_analysis_boundary", sealed["rerun_allowed"] is False and sealed["step31_6_authorized"] is False)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_7_paper_evidence_contract_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "read_only_package_authorized": passed,
        "step31_6_authorized": False,
        "next_gate": contract["frozen_boundaries"]["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_7_EVIDENCE_CONTRACT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
