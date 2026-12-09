#!/usr/bin/env python3
"""Audit exact Step-30.5-v4/30.6 fairness before RL training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_training_protocol.json"
OUTPUT = ROOT / "results/step_30_6_training_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    scratch = json.loads((ROOT / "results/step_30_5_training_protocol_v4.json").read_text(encoding="utf-8"))
    checks = []
    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})
    check("same_seeds", protocol["training_seeds"] == scratch["training_seeds"])
    check("same_streams", protocol["training_condition_streams"] == scratch["training_condition_streams"])
    check("same_training", protocol["training"] == scratch["training"])
    check("same_normalization", protocol["normalization"] == scratch["normalization"])
    check("same_reward", protocol["reward"] == scratch["reward"])
    check("same_safety", protocol["safety_supervision"] == scratch["safety_supervision"])
    check("same_development_conditions", protocol["development_conditions"] == scratch["development_conditions"])
    check("same_faults", protocol["development_faults"] == scratch["development_faults"])
    check("same_selection", protocol["model_selection"] == scratch["model_selection"])
    check("five_initializers", len(protocol["lfd_initializers"]["seed_mapping"]) == 5)
    check("mean_only", protocol["fairness_against_scratch_v4"]["only_mean_actor_initialization_differs"] is True)
    check("ratio_gate", protocol["sample_efficiency_gate"]["maximum_ratio"] == 0.75)
    check("sealed_closed", protocol["shared_sealed"]["executed_in_step_30_6_training"] is False)
    for relative, expected in protocol["frozen_source_hashes"].items():
        check(f"source_{relative}", sha256(ROOT / relative) == expected)
    for seed, row in protocol["lfd_initializers"]["seed_mapping"].items():
        check(f"initializer_{seed}", sha256(ROOT / row["path"]) == row["sha256"])
    check("scratch_result_hash", sha256(ROOT / protocol["scratch_v4_reference"]["path"]) == protocol["scratch_v4_reference"]["sha256"])
    check("shared_sealed_hash", sha256(ROOT / protocol["shared_sealed"]["path"]) == protocol["shared_sealed"]["sha256"])
    passed = all(row["passed"] for row in checks)
    payload = {"schema": "step_30_6_training_protocol_audit_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "checks": checks}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_TRAINING_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
