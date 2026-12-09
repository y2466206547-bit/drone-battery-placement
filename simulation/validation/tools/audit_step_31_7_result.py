#!/usr/bin/env python3
"""Audit the derived Step31.7 paper evidence without re-running experiments."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTRACT = RESULTS / "step_31_7_paper_evidence_contract.json"
ANALYSIS = RESULTS / "step_31_7_paper_evidence_analysis.json"
OUTPUT = RESULTS / "step_31_7_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.7 result audit already exists")
    contract = json.loads(CONTRACT.read_text())
    analysis = json.loads(ANALYSIS.read_text())
    sealed = json.loads((RESULTS / "step_31_5_sealed_analysis.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", analysis["schema"] == "step_31_7_paper_evidence_analysis_v1")
    check("status", analysis["status"] == "completed_read_only_paper_evidence_pending_user_review")
    check("contract_hash", analysis["contract_sha256"] == sha256(CONTRACT))
    check("source_hashes", all(sha256(ROOT / path) == digest for path, digest in analysis["source_hashes"].items()))
    check("eight_arms", len(analysis["main_comparison_rows"]) == 8)
    rows = {row["arm_id"]: row for row in analysis["main_comparison_rows"]}
    check("all_arm_ids", set(rows) == set(sealed["arm_summaries"]))
    for arm_id, row in rows.items():
        source = sealed["arm_summaries"][arm_id]["cohorts"]["all_supported"]
        check(f"{arm_id}_counts", row["success_count"] == source["total_success_count"] and row["condition_count"] == source["total_condition_count"])
        check(f"{arm_id}_rate", abs(row["success_rate"] - source["total_success_count"] / source["total_condition_count"]) < 1e-15)
        check(f"{arm_id}_unsafe", row["unsafe_event_count"] == 0)
    primary = analysis["primary_teacher_tradeoff"]
    old = analysis["step30_reliability_recovery"]
    no_q = analysis["ablation_q_filter"]
    no_demo = analysis["ablation_demo_critic_replay"]
    check("teacher_counts", primary["candidate_success_count"] == 943 and primary["reference_success_count"] == 959)
    check("teacher_success_diff", abs(primary["candidate_minus_reference_success_rate"] + 0.016666666666666607) < 1e-15)
    check("teacher_success_ci", primary["success_rate_difference_ci95"] == [-0.034375, -0.003125])
    check("teacher_efficiency", primary["reference_minus_candidate_median_decisions"] == 44.0 and primary["decision_savings_ci95"] == [42.5, 47.0])
    check("teacher_relative", abs(primary["relative_median_decision_improvement"] - 0.14332247557003258) < 1e-15)
    check("step30_recovery", old["candidate_success_count"] == 943 and old["reference_success_count"] == 850 and old["success_rate_difference_ci95"] == [0.03854166666666667, 0.165625])
    check("no_q_negative", no_q["candidate_success_count"] == no_q["reference_success_count"] == 943 and no_q["reference_minus_candidate_median_decisions"] == 0.0)
    check("no_demo_supported", no_demo["candidate_success_count"] == 943 and no_demo["reference_success_count"] == 897 and no_demo["success_rate_difference_ci95"][0] > 0.0)
    hypotheses = analysis["hypotheses"]
    check("hypotheses", hypotheses["H31_A_reliability_preservation"]["passed"] is False and hypotheses["H31_B_efficiency"]["passed"] is True and hypotheses["H31_D_safety"]["passed"] is True and hypotheses["H31_E_genuine_rl"]["passed"] is True)
    claims = {row["claim_id"]: row for row in analysis["claim_rows"]}
    check("claim_count", set(claims) == {"C31-1", "C31-2", "C31-3", "C31-4", "C31-5", "C31-6"})
    check("negative_claims", claims["C31-4"]["status"] == "not_supported" and claims["C31-5"]["status"] == "not_supported")
    check("demo_claim", claims["C31-1"]["status"] == "supported")
    check("publication_boundary", analysis["publication_assessment"]["honest_mixed_result_paper_supported"] is True and analysis["publication_assessment"]["strong_dominance_paper_supported"] is False)
    scope = analysis["scope"]
    check("read_only_scope", scope["training_or_simulation_executed_in_step31_7"] is False and scope["full_isaac_gui_video_executed"] is False and scope["real_robot_executed"] is False)
    check("step31_6_skipped", scope["step31_6_executed"] is False and scope["sealed_rerun_allowed"] is False)
    check("next_gate", analysis["next_gate"] == contract["frozen_boundaries"]["next_gate"])
    with (RESULTS / "step_31_7_main_comparison.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    check("csv_rows", len(csv_rows) == 8)
    for path in [
        RESULTS / "step_31_7_claims_matrix.md", RESULTS / "step_31_7_conference_paper_outline.md",
        RESULTS / "step_31_7_thesis_chapter_outline.md", RESULTS / "step_31_7_reproducibility_index.md",
        RESULTS / "step_31_7_reliability_efficiency.png", RESULTS / "step_31_7_method_evolution.png",
    ]:
        check(f"artifact_{path.name}", path.is_file() and path.stat().st_size > 500)
    text_blob = "\n".join((RESULTS / name).read_text() for name in [
        "step_31_7_claims_matrix.md", "step_31_7_conference_paper_outline.md", "step_31_7_thesis_chapter_outline.md"
    ])
    for phrase in ["H31-A", "Q-filter", "不支持", "可靠性", "效率", "unsafe", "实机"]:
        check(f"text_boundary_{phrase}", phrase in text_blob)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_7_result_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "sealed_rerun_allowed": False, "step31_6_executed": False,
        "next_gate": analysis["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_7_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
