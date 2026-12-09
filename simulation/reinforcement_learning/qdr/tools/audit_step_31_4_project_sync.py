#!/usr/bin/env python3
"""Audit Step31.4 result and project-document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 project sync audit already exists")
    preflight = json.loads((RESULTS / "step_31_4_formal_protocol_audit.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_4_formal_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_4_formal_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_4_result_audit.json").read_text())
    documents = {path: (ROOT / path).read_text() for path in ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]}
    summary = (RESULTS / "step_31_4_summary.md").read_text()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("protocol_audit_84", preflight["passed"] is True and preflight["passed_count"] == 84)
    check("evaluation_100", evaluation["passed"] is True and evaluation["passed_count"] == 100)
    check("result_audit_81", result_audit["passed"] is True and result_audit["passed_count"] == 81)
    check("readiness_pass", analysis["formal_readiness_gate_pass"] is True)
    check("five_eligible", analysis["aggregate"]["eligible_seed_count"] == 5)
    check("success_160", analysis["aggregate"]["total_development_success_count"] == 160)
    check("faults_40", analysis["aggregate"]["development_fault_safe_total"] == 40)
    check("unsafe_zero", analysis["aggregate"]["unsafe_event_count"] == 0)
    check("median_reduction", analysis["aggregate"]["median_seed_paired_decision_reduction_fraction"] > 0.154)
    check("minimum_reduction", analysis["aggregate"]["minimum_seed_paired_decision_reduction_fraction"] > 0.129)
    check("sealed_false", analysis["old_or_future_sealed_used"] is False and analysis["step31_5_executed"] is False)
    models = sorted((RESULTS / "step_31_4_formal_models").glob("*/*.pt"))
    check("five_models", len(models) == 5)
    check("models_nonempty", all(path.stat().st_size > 0 for path in models))
    check("summary_has_selected_steps", all(token in summary for token in ["31200000 | 20k", "31200001 | 10k", "31200002 | 10k", "31200003 | 5k", "31200004 | 10k"]))
    check("summary_has_positive_result", "中位`15.41%`" in summary and "最差种子`12.92%`" in summary)
    check("summary_has_degradation", "最低成功数可降至`26/32`" in summary and "持续训练或取最终模型必然更好" in summary)
    check("summary_denies_sealed_claim", "不是H31-A至H31-E" in summary)
    for name, text in documents.items():
        check(f"{name}_has_step31_4", "31.4" in text)
        check(f"{name}_has_step31_5_gate", "31.5" in text and any(token in text for token in ["检查门", "用户检查", "用户门", "sealed前"]))
        check(f"{name}_has_five_seed_result", any(token in text for token in ["五个正式", "五正式", "五种子", "五模型"]))
        check(f"{name}_has_1541", "15.41%" in text)
    current = documents["README.md"][:3500] + documents["PROJECT_STATUS.md"][:12000] + documents["RESEARCH_ROADMAP.md"][:14000] + documents["steps/README.md"][:1200]
    check("current_no_stale_31_4_gate", "当前停在31.4" not in current and "停在31.4训练前" not in current)
    check("readme_execution_totals", "400000" in documents["README.md"] and "199365" in documents["README.md"])
    check("project_has_formal_details", all(token in documents["PROJECT_STATUS.md"] for token in ["84/84", "100/100", "81/81", "26/32"]))
    check("paper_claim_boundary", "不得写成H31-A至H31-E独立成立" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_step31_4_row", "Step31.4正式五种子训练" in documents["RESEARCH_ROADMAP.md"])
    check("steps_has_execution_tools", all(token in documents["steps/README.md"] for token in ["run_step_31_4_formal_training.py", "evaluate_step_31_4_formal_training.py", "audit_step_31_4_result.py"]))
    check("log_has_stop_boundary", "未经确认不得生成或打开sealed" in documents["STEP_31_LOG.md"])
    check("no_step31_video", not any(path.name.startswith("step_31") for path in (ROOT / "videos").glob("*")))
    check("next_gate", analysis["next_gate"] == "user_review_before_step31_5_one_shot_sealed")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4_project_sync_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks,
        "next_gate": "user_review_before_step31_5_one_shot_sealed",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
