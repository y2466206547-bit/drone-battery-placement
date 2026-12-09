#!/usr/bin/env python3
"""Audit the bounded Step-30.5 tuning protocol before execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_5_tuning_protocol.json"
OUTPUT = ROOT / "results/step_30_5_tuning_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, passed: bool, observed=None) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": observed})

    check("three_candidates", len(payload["candidates"]) == 3, len(payload["candidates"]))
    check("two_tuning_seeds", len(payload["tuning_seeds"]) == 2, payload["tuning_seeds"])
    check("new_tuning_seeds", not set(payload["tuning_seeds"]) & set(payload["final_confirmation"]["training_seeds"]))
    check("same_streams", payload["same_training_streams_across_candidates"] is True)
    check("sealed_closed", payload["shared_sealed"]["executed"] is False)
    sealed_path = ROOT / payload["shared_sealed"]["path"]
    check("sealed_hash", sha256(sealed_path) == payload["shared_sealed"]["sha256"])
    normalization_path = ROOT / payload["normalization"]["path"]
    check("normalization_hash", sha256(normalization_path) == payload["normalization"]["sha256"])
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    check("normalization_no_sealed", normalization["sealed_data_used"] is False)
    check("safety_not_relaxed", normalization["safety_threshold_changed"] is False)
    check("nine_std_floor_dimensions", len(normalization["std_floor_changes"]) == 9)
    for candidate in payload["candidates"]:
        path = ROOT / candidate["protocol_path"]
        check(f"{candidate['candidate_id']}_hash", sha256(path) == candidate["protocol_sha256"])
        protocol = json.loads(path.read_text(encoding="utf-8"))
        check(f"{candidate['candidate_id']}_seeds", protocol["training_seeds"] == payload["tuning_seeds"])
        check(f"{candidate['candidate_id']}_budget", protocol["training"]["environment_steps_total"] == 80000)
        check(f"{candidate['candidate_id']}_sealed", protocol["shared_sealed"]["executed_in_step_30_5"] is False)
        check(f"{candidate['candidate_id']}_reward", protocol["reward"]["functional_form_frozen"] is True)
        check(f"{candidate['candidate_id']}_shield", protocol["safety_supervision"]["traditional_environment_shield_final_authority"] is True)
    passed = all(row["passed"] for row in checks)
    result = {
        "schema": "step_30_5_tuning_protocol_audit_v1",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_TUNING_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
