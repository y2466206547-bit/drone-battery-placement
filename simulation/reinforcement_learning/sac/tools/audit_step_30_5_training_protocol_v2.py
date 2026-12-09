#!/usr/bin/env python3
"""Audit the Step-30.5 v2 metric correction before restarted training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results/step_30_5_training_protocol.json"
V2 = ROOT / "results/step_30_5_training_protocol_v2.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_v2_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 v2 audit")
    v1 = json.loads(V1.read_text(encoding="utf-8"))
    v2 = json.loads(V2.read_text(encoding="utf-8"))
    failure = json.loads((ROOT / v2["v1_protocol_failure"]["path"]).read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("v2_schema", v2["schema"] == "step_30_5_training_protocol_v2")
    check("metric_correction_status", v2["status"] == "frozen_metric_correction_before_any_model_freeze")
    check("v1_failure_preserved", sha256(ROOT / v2["v1_protocol_failure"]["path"]) == v2["v1_protocol_failure"]["sha256"])
    check("v1_not_accepted", failure["accepted"] is False)
    check("v1_no_checkpoint", failure["formal_model_checkpoint_created"] is False)
    check("v1_no_result", failure["formal_training_result_created"] is False)
    check("v1_not_selected", failure["result_used_for_model_selection"] is False)
    check("v1_sealed_closed", failure["shared_sealed_conditions_changed_or_executed"] is False)
    for key in (
        "training_seeds", "training_condition_streams", "training", "normalization",
        "calibration", "reward", "safety_supervision", "development_conditions",
        "development_conditions_sha256", "development_faults",
        "development_faults_sha256", "shared_sealed",
    ):
        check(f"unchanged_{key}", v2[key] == v1[key])
    scope = v2["v2_change_scope"]
    check("metric_only", scope["sample_efficiency_denominator_semantics_only"] is True)
    check("no_hyperparameter_change", scope["hyperparameters_changed"] is False)
    check("no_condition_change", scope["training_conditions_changed"] is False and scope["development_conditions_changed"] is False)
    check("no_reward_safety_change", scope["reward_or_safety_changed"] is False)
    check("no_sealed_change", scope["shared_sealed_changed_or_executed"] is False)
    check("success_threshold", v2["development_gates"]["success_count_for_80_percent"] == 26)
    check("authority_threshold", v2["development_gates"]["learning_qualified_minimum_authority_fraction"] == 0.80)
    check("joint_metric_definition", "same_evaluation" in v2["development_gates"]["steps_to_80_definition"])
    check("sealed_hash_still_exact", sha256(ROOT / v2["shared_sealed"]["path"]) == v2["shared_sealed"]["sha256"])
    for relative, expected in v2["frozen_source_hashes"].items():
        check(f"source_{relative}", sha256(ROOT / relative) == expected)
    check("v2_training_absent", not (ROOT / "results/step_30_5_training_v2.json").exists())
    check("v2_models_absent", not (ROOT / "results/step_30_5_scratch_sac_v2").exists())
    check("v2_evaluation_absent", not (ROOT / "results/step_30_5_evaluation_v2.json").exists())
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_training_protocol_v2_audit_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "shared_sealed_executed": False,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_PROTOCOL_V2_AUDIT: {'PASS' if accepted else 'FAIL'} ({payload['passed_check_count']}/{payload['check_count']} checks, sealed closed)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
