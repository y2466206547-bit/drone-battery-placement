#!/usr/bin/env python3
"""Audit Step31.3 result and project-document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_3_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 project sync audit already exists")
    protocol_audit = json.loads((RESULTS / "step_31_3_bounded_protocol_audit.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_3_bounded_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_3_bounded_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_3_result_audit.json").read_text())
    documents = {
        path: (ROOT / path).read_text()
        for path in [
            "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
            "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md",
        ]
    }
    summary = (RESULTS / "step_31_3_summary.md").read_text()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("protocol_audit_80", protocol_audit["passed"] is True and protocol_audit["passed_count"] == 80)
    check("evaluation_77", evaluation["passed"] is True and evaluation["passed_count"] == 77)
    check("result_audit_70", result_audit["passed"] is True and result_audit["passed_count"] == 70)
    check("directional_gate_pass", analysis["directional_gate_pass"] is True)
    check("selected_candidate_050", analysis["selected_candidate_id"] == "demo_fraction_050")
    selected = analysis["selected_candidate"]
    check("selected_two_eligible_seeds", selected["eligible_seed_count"] == 2)
    check("selected_64_success", selected["total_success_count"] == 64)
    check("selected_faults_16", selected["fault_safe_total"] == 16)
    check("selected_unsafe_zero", selected["unsafe_event_count"] == 0)
    check("selected_reduction_lower_bound", selected["minimum_seed_paired_decision_reduction_fraction"] > 0.14)
    check("formal_step31_4_false", analysis["formal_step31_4_training_executed"] is False)
    check("sealed_false", analysis["old_or_future_sealed_used"] is False)
    model_files = sorted((RESULTS / "step_31_3_bounded_models").glob("*/*.pt"))
    check("four_development_models", len(model_files) == 4)
    check("all_models_nonempty", all(path.stat().st_size > 0 for path in model_files))
    check("summary_has_selected_candidate", "demo_fraction_050" in summary and "14.48%" in summary and "15.38%" in summary)
    check("summary_preserves_negative_trajectory", "93.83%" in summary and "更多RL更新必然更好" in summary)
    for name, text in documents.items():
        check(f"{name}_has_step31_3", "31.3" in text)
        check(f"{name}_has_step31_4_gate", "31.4" in text and any(token in text for token in ["检查门", "用户检查", "正式五种子前"]))
        check(f"{name}_has_selected_050", any(token in text for token in ["demo=0.50", "50%候选", "demo replay 50%", "50% demo"]))
        check(f"{name}_has_direction_boundary", any(token in text for token in ["方向门", "方向通过", "方向性证据"]))
    current_sections = documents["README.md"][:3000] + documents["PROJECT_STATUS.md"][:10000] + documents["RESEARCH_ROADMAP.md"][:12000]
    check("current_sections_no_stale_31_3_gate", "当前停在31.3训练前" not in current_sections and "当前停在31.3训练授权门" not in current_sections)
    check("readme_has_execution_totals", "160000" in documents["README.md"] and "79492" in documents["README.md"])
    check("project_has_force_and_authority", "7.70/5.33 N" in documents["PROJECT_STATUS.md"] and "99.8125%/99.8113%" in documents["PROJECT_STATUS.md"])
    check("paper_denies_formal_claim", "不得写成H31-A/H31-B正式成立" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_step31_3_row", "Step31.3两候选×两种子有界开发" in documents["RESEARCH_ROADMAP.md"])
    check("steps_has_all_execution_entries", all(token in documents["steps/README.md"] for token in ["run_step_31_3_bounded_development.py", "evaluate_step_31_3_bounded_development.py", "audit_step_31_3_result.py"]))
    check("log_has_stop_boundary", "尚不能宣布H31-A/H31-B成立" in documents["STEP_31_LOG.md"])
    check("no_step31_video", not any(path.name.startswith("step_31") for path in (ROOT / "videos").glob("*")))
    check("next_gate", analysis["next_gate"] == "user_review_before_step31_4_formal_five_seed_training")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_3_project_sync_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "next_gate": "user_review_before_step31_4_formal_five_seed_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_3_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
