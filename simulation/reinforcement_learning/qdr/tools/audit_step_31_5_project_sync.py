#!/usr/bin/env python3
"""Audit Step31.5 evidence and all current project documents."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_5_project_sync_audit_v2.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.5 project sync audit already exists")
    preflight = json.loads((RESULTS / "step_31_5_sealed_protocol_audit.json").read_text())
    analysis = json.loads((RESULTS / "step_31_5_sealed_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_5_result_audit.json").read_text())
    summary = (RESULTS / "step_31_5_summary.md").read_text()
    document_paths = ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]
    documents = {path: (ROOT / path).read_text() for path in document_paths}
    hypotheses = analysis["pre_registered_hypotheses"]
    primary = analysis["paired_comparisons"]["qdr_vs_teacher"]
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("preflight_pass", preflight["passed"] is True and preflight["passed_count"] == preflight["check_count"] == 123)
    check("result_audit_pass", result_audit["passed"] is True and result_audit["passed_count"] == result_audit["check_count"] == 401)
    check("strong_false", analysis["strong_positive_claim_pass"] is False and analysis["frozen_outcome"] == "negative_or_mixed")
    check("h31a_false", hypotheses["H31_A_reliability_preservation"]["passed"] is False)
    check("h31b_true", hypotheses["H31_B_efficiency"]["passed"] is True)
    check("h31d_true", hypotheses["H31_D_safety"]["passed"] is True)
    check("h31e_true", hypotheses["H31_E_genuine_rl"]["passed"] is True)
    check("primary_counts", primary["candidate_success_count"] == 943 and primary["reference_success_count"] == 959)
    check("primary_ci", primary["success_rate_difference_ci95"] == [-0.034375, -0.003125])
    check("efficiency", primary["reference_minus_candidate_median_decisions"] == 44.0 and abs(primary["relative_median_decision_improvement"] - 0.14332247557003258) < 1e-15)
    check("episodes", all(token in summary for token in ["`6144`", "`512`", "6656"]))
    check("summary_hypotheses", all(token in summary for token in ["H31-A失败", "H31-B通过", "H31-D通过", "H31-E通过"]))
    check("summary_primary", all(token in summary for token in ["959/960", "943/960", "14.33%", "[-3.44,-0.31]"]))
    check("summary_mechanisms", all(token in summary for token in ["897/960", "Q-filter仍没有总体可靠性或效率优势证据"]))
    check("summary_no_step31_6", "当前不得启动完整Isaac" in summary and "跳过31.6" in summary)
    for path, content in documents.items():
        check(f"{path}_step31_5", "31.5" in content)
        check(f"{path}_primary_counts", "943/960" in content and "959/960" in content)
        check(f"{path}_h31a_fail", "H31-A" in content and any(token in content for token in ["失败", "未通过"]))
        check(f"{path}_efficiency", "14.33%" in content)
        check(f"{path}_step31_6_closed", "31.6" in content and any(token in content for token in ["不获授权", "不执行", "不得启动", "跳过31.6"]))
        check(f"{path}_no_q_claim", "Q-filter" in content and any(token in content for token in ["无总体优势证据", "没有总体", "仍无证据"]))
    current = documents["README.md"][:5000] + documents["PROJECT_STATUS.md"][:18000] + documents["RESEARCH_ROADMAP.md"][:18000] + documents["steps/README.md"][:1800]
    check("current_not_presealed", "当前停在31.5一次性" not in current and "当前仍停在Step31.5一次性" not in current)
    check("readme_current", "联合强门未通过" in documents["README.md"] and "建议确认后跳过31.6" in documents["README.md"])
    check("project_current", "Step31.5冻结为负/混合结果" in documents["PROJECT_STATUS.md"])
    check("paper_claim_boundary", "不能使用“同时保持教师可靠性并提高效率”的强标题" in documents["PAPER_LOGIC.md"])
    check("roadmap_row", "Step31.5一次性全新Tier A sealed（完成、强门失败）" in documents["RESEARCH_ROADMAP.md"])
    check("steps_tools", all(token in documents["steps/README.md"] for token in ["run_step_31_5_sealed_matrix.py", "analyze_step_31_5_sealed.py", "audit_step_31_5_result.py"]))
    check("log_status", "| 31.6 |" in documents["STEP_31_LOG.md"] and "不获授权" in documents["STEP_31_LOG.md"])
    check("no_step31_video", not any(path.name.startswith("step_31") for path in (ROOT / "videos").glob("*")))
    check("no_step31_6_result", not any(RESULTS.glob("step_31_6*")))
    check("sealed_no_rerun", analysis["rerun_allowed"] is False and analysis["post_result_training_tuning_selection_or_threshold_change"] is False)
    check("next_gate", analysis["next_gate"] == "user_review_before_conditional_step31_6_full_isaac")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_5_project_sync_audit_v2", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "step31_6_authorized": False,
        "recommended_next": "user_review_then_step31_7_paper_evidence_package",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_5_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
