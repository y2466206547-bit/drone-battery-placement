#!/usr/bin/env python3
"""Audit the tuned Step-30.5 confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_5_training_protocol_v4.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_v4_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []

    def check(name: str, passed: bool, observed=None) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": observed})

    check("five_final_seeds", payload["training_seeds"] == [305000, 305001, 305002, 305003, 305004])
    check("five_times_80k", payload["training"]["environment_steps_per_seed"] == 80000 and payload["training"]["environment_steps_total"] == 400000)
    check("selected_update_density", payload["training"]["update_every_environment_steps"] == 2)
    check("selected_learning_rate", payload["training"]["learning_rate"] == 3e-4)
    check("reward_frozen", payload["reward"]["functional_form_frozen"] is True)
    check("shield_final_authority", payload["safety_supervision"]["traditional_environment_shield_final_authority"] is True)
    check("force_limit_30n", payload["safety_supervision"]["maximum_axial_force_n"] == 30.0)
    check("joint_learning_gate", payload["development_gates"]["learning_qualified_minimum_authority_fraction"] == 0.8)
    check("sealed_closed", payload["shared_sealed"]["executed_in_step_30_5"] is False)
    check("tuning_seeds_disjoint", payload["tuning_provenance"]["tuning_seeds_disjoint_from_final_seeds"] is True)
    check("v3_preserved", sha256(ROOT / payload["v3_formal_negative_preserved"]["path"]) == payload["v3_formal_negative_preserved"]["sha256"])
    check("tuning_hash", sha256(ROOT / payload["tuning_provenance"]["path"]) == payload["tuning_provenance"]["sha256"])
    check("normalization_hash", sha256(ROOT / payload["normalization"]["path"]) == payload["normalization"]["sha256"])
    for relative, expected in payload["frozen_source_hashes"].items():
        check(f"source_{relative}", sha256(ROOT / relative) == expected)
    passed = all(row["passed"] for row in checks)
    result = {
        "schema": "step_30_5_training_protocol_v4_audit",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_V4_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
