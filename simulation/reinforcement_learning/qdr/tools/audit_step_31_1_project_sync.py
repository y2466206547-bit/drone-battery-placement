#!/usr/bin/env python3
"""Audit Step31.1 document synchronization without executing learning code."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_1_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.1 sync audit already exists")
    contract = json.loads((RESULTS / "step_31_1_ai_method_contract.json").read_text())
    feasibility = json.loads((RESULTS / "step_31_1_data_feasibility_audit.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_1_contract_evaluation.json").read_text())
    documents = {
        path: (ROOT / path).read_text()
        for path in [
            "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
            "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md",
        ]
    }
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("contract_frozen", contract["status"] == "frozen_before_step31_2_implementation")
    check("feasibility_pass", feasibility["passed"] is True and feasibility["passed_count"] == 17)
    check("contract_audit_pass", evaluation["passed"] is True and evaluation["passed_count"] == 64)
    check("summary_present", (RESULTS / "step_31_1_summary.md").is_file())
    check("definition_present", (RESULTS / "step_31_definition.md").is_file())
    check("step31_log_present", (ROOT / "STEP_31_LOG.md").is_file())
    for name, text in documents.items():
        check(f"{name}_dated_2026_08_27", "2026-08-27" in text)
        check(f"{name}_has_step31_1", "31.1" in text)
        check(f"{name}_has_qdr_sac", "QDR-SAC" in text)
        check(f"{name}_has_user_gate", any(token in text for token in ["用户检查", "用户确认", "用户门"]))
    check("readme_has_no_execution_boundary", "没有实现算法、训练模型或启动仿真/GUI/视频" in documents["README.md"])
    check("project_has_hypothesis_gate", "-2" in documents["PROJECT_STATUS.md"] and "10%" in documents["PROJECT_STATUS.md"])
    check("paper_has_innovation_boundary", "不能单独冒充创新" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_step31_row", "Step31.1 QDR-SAC研究合同" in documents["RESEARCH_ROADMAP.md"])
    check("steps_has_tool_entries", all(token in documents["steps/README.md"] for token in ["build_step_31_1_contract.py", "audit_step_31_1_contract.py"]))
    check("step31_log_has_seven_substeps", all(f"31.{index}" in documents["STEP_31_LOG.md"] for index in range(1, 8)))
    check("step30_log_transition_recorded", "STEP_31_LOG.md" in (ROOT / "STEP_30_LOG.md").read_text())
    check("sealed_forbidden", any("sealed_lfd_test" in row for row in contract["data_permissions"]["forbidden_for_training_tuning_or_checkpoint_selection"]))
    check("no_training_or_simulation", contract["step31_1_execution"]["model_trained"] is False and feasibility["no_training_or_simulation_executed"] is True)
    check("no_step31_model_files", not any((RESULTS / directory).exists() for directory in ["step_31_models", "step_31_2_models", "step_31_3_models"]))
    check("no_step31_video", not any(path.name.startswith("step_31") for path in (ROOT / "videos").glob("*")))

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_1_project_sync_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "next_gate": "user_review_before_step31_2_algorithm_implementation",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_1_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
