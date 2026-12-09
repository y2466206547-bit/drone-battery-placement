#!/usr/bin/env python3
"""Audit Step30.9-C1 evidence decision and six-document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_30_9c1_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step30.9-C1 sync audit already exists")
    analysis = json.loads((RESULTS / "step_30_9c1_thesis_evidence_analysis.json").read_text())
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

    project = analysis["project_status_decision"]
    publication = analysis["graduation_and_publication_assessment"]
    next_research = analysis["recommended_next_research"]
    check("analysis_overall_pass", analysis["overall_audit_pass"] is True)
    check("all_source_hashes_present", len(analysis["source_hashes"]) == 15 and all(len(value) == 64 for value in analysis["source_hashes"].values()))
    check("nine_step_rows_present", len(analysis["step_evidence_rows"]) == 9)
    check("learning_chain_complete", analysis["learning_chain_execution_complete"] is True and all(analysis["learning_chain_checks"].values()))
    check("step30_execution_complete", project["step30_execution_complete"] is True)
    check("step30_acceptance_failed", project["step30_acceptance_passed"] is False)
    check("no_more_step30_9_recommended", project["additional_step30_9_full_isaac_confirmation_recommended_now"] is False)
    check("thesis_evidence_sufficient", publication["thesis_ai_chapter_evidence_sufficient"] is True)
    check("strong_positive_not_claimed", publication["strong_positive_method_paper_ready"] is False)
    check("mixed_submission_possible", publication["conference_submission_possible_with_honest_mixed_story"] is True)
    check("h2_h3_preserved_negative", analysis["hypothesis_outcomes"]["h2_method_vs_scratch_noninferiority"] is False and analysis["hypothesis_outcomes"]["h3_method_vs_analytic_advantage"] is False)
    check("h1_h4_preserved_positive", analysis["hypothesis_outcomes"]["h1_sample_efficiency"] is True and analysis["hypothesis_outcomes"]["h4_safety"] is True)
    check("zero_step_advantage_preserved", analysis["key_mechanism_result"]["post_update_minus_zero_step_percentage_points"] < -11.0)
    check("step31_not_authorized", next_research["step"] == "Step31" and next_research["authorized_to_start"] is False)
    check("no_training_or_simulation", analysis["no_training_or_simulation_executed"] is True)
    check("physical_separate_from_ai", analysis["physical_boundary"]["separate_from_ai_contribution"] is True)
    for name, text in documents.items():
        check(
            f"{name}_has_current_c1_semantics",
            all(token in text for token in ["C1", "执行完成", "验收", "Step31"]),
        )
    check("readme_has_graduation_assessment", "足以支撑硕士论文AI章节" in documents["README.md"] and "H2/H3失败" in documents["README.md"])
    check("project_status_has_execution_distinction", "研究执行完成" in documents["PROJECT_STATUS.md"] and "严格验收通过" in documents["PROJECT_STATUS.md"])
    check("paper_logic_has_claim_boundary", "不能以“LfD+RL性能优于基线”" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_c1_row", "Step30.9-C1论文证据审计" in documents["RESEARCH_ROADMAP.md"])
    check("steps_readme_has_tool_entry", "analyze_step_30_9c1_thesis_evidence.py" in documents["steps/README.md"])
    check("step30_log_has_item16", "16. Step30.9-C1只读对账" in documents["STEP_30_LOG.md"])
    check("summary_present", (RESULTS / "step_30_9c1_thesis_evidence_summary.md").is_file())
    check("no_c1_gui_or_video", not any("video" in path.name.lower() or "gui" in path.name.lower() for path in RESULTS.glob("step_30_9c1*")))
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_9c1_project_sync_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "step30_label": project["step30_label"],
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_30_9C1_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
