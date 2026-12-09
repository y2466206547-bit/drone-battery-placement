#!/usr/bin/env python3
"""Audit Step-30.5 v3 before the complete five-seed restart."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results/step_30_5_training_protocol_v2.json"
V3 = ROOT / "results/step_30_5_training_protocol_v3.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_v3_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 v3 audit")
    v2 = json.loads(V2.read_text(encoding="utf-8"))
    v3 = json.loads(V3.read_text(encoding="utf-8"))
    failure = json.loads((ROOT / v3["v2_protocol_failure"]["path"]).read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("v3_schema", v3["schema"] == "step_30_5_training_protocol_v3")
    check("v3_status", v3["status"] == "frozen_selection_correction_before_complete_five_seed_result")
    check("v2_failure_hash", sha256(ROOT / v3["v2_protocol_failure"]["path"]) == v3["v2_protocol_failure"]["sha256"])
    check("v2_not_accepted", failure["accepted"] is False)
    check("v2_partial_excluded", failure["partial_checkpoint_used_for_final_selection"] is False)
    check("v2_sealed_closed", failure["shared_sealed_conditions_changed_or_executed"] is False)
    for key in (
        "training_seeds", "training_condition_streams", "training", "normalization",
        "calibration", "reward", "safety_supervision", "development_conditions",
        "development_conditions_sha256", "development_faults",
        "development_faults_sha256", "development_gates", "shared_sealed",
    ):
        check(f"unchanged_{key}", v3[key] == v2[key])
    scope = v3["v3_change_scope"]
    check("selection_only", scope["eligibility_before_ranking_only"] is True)
    check("no_hyperparameter_change", scope["hyperparameters_changed"] is False)
    check("no_condition_change", scope["training_conditions_changed"] is False and scope["development_conditions_changed"] is False)
    check("no_reward_safety_change", scope["reward_or_safety_thresholds_changed"] is False)
    check("no_sealed_change", scope["shared_sealed_changed_or_executed"] is False)
    check("partial_checkpoint_forbidden", scope["v2_partial_checkpoint_eligible_for_final_selection"] is False)
    selection = v3["model_selection"]
    check("eligibility_first", len(selection["eligibility_first"]) == 4)
    check("authority_before_ranking", selection["eligibility_first"][0] == "learned_authority_fraction_at_least_0p80")
    check("development_only", selection["uses_development_only"] is True and selection["sealed_used"] is False)
    check("sealed_hash", sha256(ROOT / v3["shared_sealed"]["path"]) == v3["shared_sealed"]["sha256"])
    for relative, expected in v3["frozen_source_hashes"].items():
        check(f"source_{relative}", sha256(ROOT / relative) == expected)
    check("v3_training_absent", not (ROOT / "results/step_30_5_training_v3.json").exists())
    check("v3_models_absent", not (ROOT / "results/step_30_5_scratch_sac_v3").exists())
    check("v3_evaluation_absent", not (ROOT / "results/step_30_5_evaluation_v3.json").exists())
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_training_protocol_v3_audit_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "shared_sealed_executed": False,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_PROTOCOL_V3_AUDIT: {'PASS' if accepted else 'FAIL'} ({payload['passed_check_count']}/{payload['check_count']} checks, sealed closed)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
