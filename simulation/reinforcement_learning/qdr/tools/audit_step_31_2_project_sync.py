#!/usr/bin/env python3
"""Audit Step31.2 implementation/result/document synchronization."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_2_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.2 project sync audit already exists")
    tests = json.loads((RESULTS / "step_31_2_backend_unit_tests.json").read_text())
    backend_audit = json.loads((RESULTS / "step_31_2_backend_audit.json").read_text())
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

    check("unit_tests_pass", tests["passed"] is True and tests["passed_count"] == 64)
    check("backend_audit_pass", backend_audit["passed"] is True and backend_audit["passed_count"] == 61)
    check("backend_source_present", (ROOT / "steps/step_31_2_qdr_sac.py").is_file())
    check("definition_present", (RESULTS / "step_31_2_backend_definition.md").is_file())
    check("summary_present", (RESULTS / "step_31_2_summary.md").is_file())
    for name, text in documents.items():
        check(f"{name}_has_step31_2", "31.2" in text)
        check(f"{name}_has_64_of_64", "64/64" in text or "64项" in text)
        check(f"{name}_has_61_of_61", "61/61" in text or "61项" in text)
        check(f"{name}_has_step31_3_gate", "31.3" in text and any(token in text for token in ["检查", "用户门", "训练门", "授权门"]))
    check("readme_has_execution_boundary", "实际train只做身份与生产配置加载且梯度更新0次" in documents["README.md"])
    check("project_has_implementation_details", all(token in documents["PROJECT_STATUS.md"] for token in ["critic warm-start", "min(Q1,Q2)", "checkpoint拒绝0环境步"]))
    check("paper_denies_performance_claim", "不能提前写成性能改进" in documents["PAPER_LOGIC.md"])
    check("roadmap_has_step31_2_row", "Step31.2 QDR-SAC后端" in documents["RESEARCH_ROADMAP.md"])
    check("steps_has_all_entries", all(token in documents["steps/README.md"] for token in ["step_31_2_qdr_sac.py", "test_step_31_2_qdr_sac_backend.py", "audit_step_31_2_backend.py"]))
    check("log_has_test_values_not_adopted", "不是采用超参数" in documents["STEP_31_LOG.md"])
    check("no_step31_model_directories", not any((RESULTS / name).exists() for name in ["step_31_models", "step_31_2_models", "step_31_3_models"]))
    check("no_step31_checkpoint", not any(RESULTS.glob("step_31*.pt")))
    check("no_step31_video", not any(path.name.startswith("step_31") for path in (ROOT / "videos").glob("*")))
    check("training_false", tests["execution_boundary"]["formal_training_executed"] is False)
    check("simulation_false", tests["execution_boundary"]["tier_a_or_isaac_simulation_executed"] is False)
    check("next_gate", backend_audit["next_gate"] == "user_review_before_step31_3_protocol_and_bounded_training")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_2_project_sync_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "next_gate": "user_review_before_step31_3_protocol_and_bounded_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_2_PROJECT_SYNC: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
