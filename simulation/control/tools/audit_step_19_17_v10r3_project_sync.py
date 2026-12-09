#!/usr/bin/env python3
"""Audit Step19.17-v10-R3 evidence and six-document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_19_17_v10r3_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("R3 project sync audit already exists")
    r3 = json.loads((RESULTS / "step_19_17_v10r3_force_authority_matrix.json").read_text())
    infrastructure = json.loads((RESULTS / "step_19_17_v10r3_infrastructure_analysis.json").read_text())
    r3r1 = json.loads((RESULTS / "step_19_17_v10r3r1_force_authority_matrix.json").read_text())
    integration = json.loads((RESULTS / "step_19_17_v10r3r1_integration_analysis.json").read_text())
    r3r2 = json.loads((RESULTS / "step_19_17_v10r3r2_force_authority_matrix.json").read_text())
    analysis = json.loads((RESULTS / "step_19_17_v10r3r2_force_authority_analysis.json").read_text())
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

    check("r3_rows_complete_invalid", r3["complete"] is True and r3["status"] == "complete_invalid" and len(r3["runs"]) == 3)
    check("r3_infrastructure_only", infrastructure["physical_conclusion_permitted"] is False and infrastructure["classification"].endswith("sandbox_gpu_invisibility"))
    check("r3_invalid_rows_not_rerun", infrastructure["completed_case_rerun_permitted"] is False)
    check("r3r1_three_safe_measurements", len(r3r1["runs"]) == 3 and sum(row["safe"] for row in r3r1["runs"]) == 3)
    check("r3r1_drive_contract_overwritten", all(row["final"].get("drive_readback_exact") is False for row in r3r1["runs"]))
    check("r3r1_physical_response_not_claimed", integration["physical_force_response_conclusion_permitted"] is False)
    check("r3r1_parent_override_identified", "Step19.16" in integration["root_cause"] and "235 N" in integration["root_cause"])
    check("r3r2_three_rows_complete", r3r2["complete"] is True and len(r3r2["runs"]) == 3)
    check("r3r2_two_valid_safe", sum(row["valid_run"] for row in r3r2["runs"]) == 2 and sum(row["safe"] for row in r3r2["runs"]) == 2)
    check("r3r2_one_failed_closed", sum(row["outcome_class"] != "measurement_complete" for row in r3r2["runs"]) == 1)
    check("r3r2_thirteen_exact_plateaus", analysis["observed_plateaus"] == 13 and analysis["exact_drive_readback_plateaus"] == 13)
    check("r3r2_force_response_linear", analysis["descending_force_response_fit"]["r_squared"] >= 0.99)
    check("r3r2_axis_semantics_resolved", analysis["maximum_local_axis_to_center_line_angle_deg"] <= 0.005)
    check("r3r2_strict_contract_failed", analysis["strict_pre_registered_three_of_three_interpretable"] is False and analysis["strict_candidate_eligible"] is False)
    check("r3r2_35n_not_robust", analysis["causal_interpretation"]["open_loop_35n_is_robust_across_three_conditions"] is False)
    check("no_full_task_opened", analysis["direction_gate"]["open_full_task_now"] is False)
    check("no_same_condition_tuning", analysis["direction_gate"]["tune_from_same_conditions"] is False)
    check("all_seed_namespaces_disjoint", not ({row["seed"] for row in r3["runs"]} & {row["seed"] for row in r3r1["runs"]}) and not ({row["seed"] for row in r3r1["runs"]} & {row["seed"] for row in r3r2["runs"]}))
    required_common = ["R3", "35 N", "Step30"]
    for name, text in documents.items():
        check(f"{name}_has_r3_current_semantics", all(token in text for token in required_common))
    check("readme_has_linear_evidence", "R²=0.99997325" in documents["README.md"] and "2/3" in documents["README.md"])
    check("project_status_has_direction_gate", "1 mm滑移恢复优先" in documents["PROJECT_STATUS.md"] and "不得启动新矩阵" in documents["PROJECT_STATUS.md"])
    check("paper_logic_has_causal_correction", "235 N命令而非投影轴错误" in documents["PAPER_LOGIC.md"] and "不能写成35 N固定下限" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_r3_row", "Step19.17-v10-R3力权限诊断" in documents["RESEARCH_ROADMAP.md"])
    check("steps_readme_has_r3r2_entry", "step_19_17_v10r3r2_post_parent_force_authority.py" in documents["steps/README.md"])
    check("step30_log_preserves_non_ai_boundary", "所有R3系列冻结且仍不计Step30 AI贡献" in documents["STEP_30_LOG.md"])
    check("summary_present", (RESULTS / "step_19_17_v10r3_force_authority_summary.md").is_file())
    check("no_gui_or_video_outputs", not any("video" in path.name.lower() for path in RESULTS.glob("step_19_17_v10r3*")))
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v10r3_project_sync_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "classification": analysis["classification"],
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R3_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
