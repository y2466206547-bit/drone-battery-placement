#!/usr/bin/env python3
"""Audit Step31.4-A result and project-document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4a_project_sync_audit_v3.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A project sync audit already exists")
    preflight = json.loads((RESULTS / "step_31_4a_ablation_protocol_audit.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_4a_ablation_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_4a_ablation_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_4a_result_audit.json").read_text())
    paths = ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]
    documents = {path: (ROOT / path).read_text() for path in paths}
    summary = (RESULTS / "step_31_4a_summary.md").read_text()
    arms = {row["candidate_id"]: row for row in analysis["arm_results"]}
    no_q = arms["without_q_filter"]
    no_demo = arms["without_demo_critic_replay"]
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("protocol_audit_74", preflight["passed"] is True and preflight["passed_count"] == 74)
    check("evaluation_189", evaluation["passed"] is True and evaluation["passed_count"] == 189)
    check("result_audit_117", result_audit["passed"] is True and result_audit["passed_count"] == 117)
    check("readiness_pass", analysis["sealed_readiness_pass"] is True)
    check("ten_models", len(list((RESULTS / "step_31_4a_ablation_models").glob("*/*.pt"))) == 10)
    check("unsafe_zero", all(row["unsafe_event_count"] == 0 for row in arms.values()))
    check("sealed_false", analysis["old_or_future_sealed_used"] is False and analysis["step31_5_executed"] is False)
    check("no_q_result", no_q["total_success_count"] == 160 and no_q["full_better_efficiency_seed_count"] == 2)
    check("no_demo_result", no_demo["total_success_count"] == 157 and no_demo["full_better_efficiency_seed_count"] == 5)
    check("summary_totals", "`800000`环境步" in summary and "`398730`次在线更新" in summary)
    check("summary_no_q", "去Q-filter仍为`160/160`" in summary and "中位`15.60%`" in summary)
    check("summary_no_demo", "`157/160`" in summary and "13.80%" in summary)
    check("summary_honest_boundary", "一项机制获得一致支持，一项机制开发集证据不充分" in summary)
    check("summary_sealed_boundary", "未经用户确认不得生成或打开Step31.5 sealed" in summary)
    for name, content in documents.items():
        check(f"{name}_has_step31_4a", "31.4-A" in content)
        check(f"{name}_has_no_q", "去Q-filter" in content)
        check(f"{name}_has_no_demo", "去demo critic/replay" in content)
        check(f"{name}_has_mixed_result", "Q-filter" in content and any(token in content for token in ["一项机制获支持", "一项机制获得一致支持", "尚无开发证据", "尚无支持", "尚未得到支持", "不支持"]))
        check(f"{name}_has_step31_5_gate", "31.5" in content and any(token in content for token in ["用户检查门", "用户门", "sealed前"]))
    check("readme_totals", "`800000`" in documents["README.md"] and "`398730`" in documents["README.md"])
    check("project_details", all(token in documents["PROJECT_STATUS.md"] for token in ["74/74", "189/189", "117/117", "157/160"]))
    check("paper_claim_boundary", "不得写成独立因果效应" in documents["PAPER_LOGIC.md"])
    check("roadmap_row", "Step31.4-A五种子匹配因果消融" in documents["RESEARCH_ROADMAP.md"])
    check("steps_tools", all(token in documents["steps/README.md"] for token in ["run_step_31_4a_formal_ablations.py", "evaluate_step_31_4a_formal_ablations.py", "audit_step_31_4a_result.py"]))
    check("log_stop", "未经确认不得生成或打开sealed" in documents["STEP_31_LOG.md"])
    check("no_step31_video", not any(path.name.startswith("step_31") for path in (ROOT / "videos").glob("*")))
    check("next_gate", analysis["next_gate"] == "user_review_before_step31_5_one_shot_sealed")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4a_project_sync_audit_v3", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks,
        "next_gate": "user_review_before_step31_5_one_shot_sealed",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4A_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
