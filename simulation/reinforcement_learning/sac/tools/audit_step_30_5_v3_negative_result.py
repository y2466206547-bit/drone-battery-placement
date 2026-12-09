#!/usr/bin/env python3
"""Confirm the expected, reproducible Step-30.5 v3 negative result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_5_training_protocol_v3.json"
TRAINING = ROOT / "results/step_30_5_training_v3.json"
EVALUATION = ROOT / "results/step_30_5_evaluation_v3.json"
OUTPUT = ROOT / "results/step_30_5_v3_negative_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 negative-result audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("protocol_v3", protocol["schema"] == "step_30_5_training_protocol_v3")
    check("protocol_hash", training["protocol_sha256"] == sha256(PROTOCOL))
    check("training_formally_rejected", training["status"] == "rejected" and training["accepted"] is False)
    check("independent_evaluation_rejected", evaluation["status"] == "rejected" and evaluation["accepted"] is False)
    failed = [row["name"] for row in evaluation["checks"] if not row["passed"]]
    check("only_expected_gate_failures", failed == ["training_accepted", "all_reached_80_percent", "all_learning_authority"], failed)
    check("independent_checks_1892_of_1895", evaluation["passed_check_count"] == 1892 and evaluation["check_count"] == 1895)
    check("five_models", len(training["members"]) == 5)
    for member in training["members"]:
        check(f"model_hash_seed_{member['seed']}", sha256(ROOT / member["model_path"]) == member["model_sha256"])
    check("steps_to_80_exact", [row["steps_to_80_percent_development_success"] for row in training["members"]] == [30000, None, 40000, 50000, None])
    check("three_of_five_qualified", sum(row["steps_to_80_percent_development_success"] is not None for row in training["members"]) == 3)
    check("selected_success_exact", training["aggregate"]["selected_success_counts"] == [31, 32, 31, 32, 32])
    check("median_qualified_steps_40000", training["aggregate"]["median_steps_to_80_percent"] == 40000.0)
    check("training_budget_400000", training["aggregate"]["environment_steps_total"] == 400000)
    check("gradient_updates_93755", training["aggregate"]["gradient_updates_total"] == 93755)
    check("zero_unsafe_training", training["aggregate"]["unsafe_event_count"] == 0)
    check("all_faults_safe", all(row["selected_development"]["summary"]["fault_safe_handling_count"] == 8 for row in training["members"]))
    check("all_selected_system_success_at_least_31", all(row["selected_development"]["summary"]["success_count"] >= 31 for row in training["members"]))
    check("failed_seeds_authority_below_80", all(training["members"][index]["selected_development"]["summary"]["learned_authority_fraction"] < 0.80 for index in (1, 4)))
    check("qualified_seeds_authority_at_least_80", all(training["members"][index]["selected_development"]["summary"]["learned_authority_fraction"] >= 0.80 for index in (0, 2, 3)))
    check("scratch_did_not_load_lfd", training["lfd_weights_loaded"] is False)
    check("training_sealed_flag_false", training["sealed_conditions_executed"] is False)
    check("evaluation_sealed_flag_false", evaluation["sealed_conditions_executed"] is False)
    check("shared_sealed_hash_unchanged", sha256(ROOT / protocol["shared_sealed"]["path"]) == protocol["shared_sealed"]["sha256"])
    check("no_sealed_open_marker", not (ROOT / "results/step_30_5_30_6_shared_sealed_open_marker.json").exists())
    check("v1_failure_preserved", (ROOT / "results/step_30_5_v1_protocol_failure.json").is_file())
    check("v2_failure_preserved", (ROOT / "results/step_30_5_v2_protocol_failure.json").is_file())
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_v3_negative_result_audit_v1",
        "date": "2026-08-22",
        "status": "confirmed_negative_result" if accepted else "audit_failed",
        "accepted_as_negative_result": accepted,
        "step_30_5_positive_gate_passed": False,
        "sealed_conditions_executed": False,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "conclusion": "Scratch SAC is seed-sensitive: 3/5 seeds reached learning-qualified development success; two remained dependent on analytic fallback. Safety and fault gates remained intact.",
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_NEGATIVE_RESULT_AUDIT: {'PASS' if accepted else 'FAIL'} ({payload['passed_check_count']}/{payload['check_count']} checks, 3/5 qualified, sealed closed)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
