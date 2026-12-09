#!/usr/bin/env python3
"""Audit Step19.17-v10-R4 evidence and six-document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_19_17_v10r4_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("R4 project sync audit already exists")
    matrix = json.loads((RESULTS / "step_19_17_v10r4_adaptive_integration_matrix.json").read_text())
    analysis = json.loads((RESULTS / "step_19_17_v10r4_adaptive_integration_analysis.json").read_text())
    protocol_audit = json.loads((RESULTS / "step_19_17_v10r4_adaptive_integration_protocol_audit.json").read_text())
    documents = {
        path: (ROOT / path).read_text()
        for path in [
            "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
            "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_30_LOG.md",
        ]
    }
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    runs = matrix["runs"]
    findings = analysis["mechanism_findings"]
    decision = analysis["decision"]
    check("protocol_audit_passed", protocol_audit["passed"] is True)
    check("three_rows_completed_once", matrix["complete"] is True and len(runs) == 3)
    check("matrix_complete_negative", matrix["status"] == "complete_negative")
    check("zero_safe_50mm", matrix["aggregate"]["safe_50mm_count"] == 0)
    check("three_real_reductions", findings["reduction_executed_3_of_3"] is True)
    check("three_recovery_latches", findings["recovery_latched_to_50n_3_of_3"] is True)
    check("three_exact_post_parent_drives", findings["post_parent_force_authority_executed_3_of_3"] is True)
    check("three_coherent_force_responses", findings["local_normal_response_coherent_3_of_3"] is True)
    check("no_235n_handoff", findings["no_235n_handoff_3_of_3"] is True)
    check("slip_gate_failed", findings["maximum_slip_at_most_1_2mm"] is False)
    check("console_hashes_match", analysis["all_console_hashes_match"] is True)
    check("causal_class_supported", analysis["causal_interpretation"]["supported"] is True)
    check("r4_not_adopted", decision["adopt_r4_into_project_baseline"] is False)
    check("step19_closed", decision["step19_closeout"] == "closed_negative_after_v10r4")
    check("no_more_step19_sim", decision["additional_step19_simulation_authorized"] is False)
    check("traditional_not_ai_boundary", "Step30" in decision["next_project_focus"])
    for name, text in documents.items():
        check(
            f"{name}_has_r4_closeout_semantics",
            all(token in text for token in ["R4", "0/3", "Step30"]),
        )
    check("readme_has_50n_limit", "50 N不足" in documents["README.md"] and "不证明实机需要235 N" in documents["README.md"])
    check("project_status_has_step19_closeout", "Step19负收口" in documents["PROJECT_STATUS.md"])
    check("paper_logic_preserves_claim_boundary", "不能写成35 N下限" in documents["PAPER_LOGIC.md"] and "不改变或增加Step30学习贡献" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_r4_row", "Step19.17-v10-R4后置自适应集成" in documents["RESEARCH_ROADMAP.md"])
    check("steps_readme_has_r4_entry", "step_19_17_v10r4_post_parent_adaptive_integration.py" in documents["steps/README.md"])
    check("step30_log_has_final_item", "15. 用户确认后完成Step19.17-v10-R4最终集成收口" in documents["STEP_30_LOG.md"])
    check("summary_present", (RESULTS / "step_19_17_v10r4_summary.md").is_file())
    check("no_gui_or_video_outputs", not any("video" in path.name.lower() for path in RESULTS.glob("step_19_17_v10r4*")))
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v10r4_project_sync_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "classification": analysis["causal_interpretation"]["classification"],
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R4_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
