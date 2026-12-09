#!/usr/bin/env python3
"""Audit the final LfD-rehearsal SAC protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_rehearsal_training_protocol.json"
OUTPUT = ROOT / "results/step_30_6_rehearsal_training_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    scratch = json.loads((ROOT / "results/step_30_5_training_protocol_v4.json").read_text(encoding="utf-8"))
    checks = []
    def check(name, value): checks.append({"name": name, "passed": bool(value)})
    check("same_seeds", p["training_seeds"] == scratch["training_seeds"])
    check("same_streams", p["training_condition_streams"] == scratch["training_condition_streams"])
    check("same_training", p["training"] == scratch["training"])
    check("same_reward", p["reward"] == scratch["reward"])
    check("same_shield", p["safety_supervision"] == scratch["safety_supervision"])
    check("rehearsal_every_one", p["demo_rehearsal"]["every_sac_updates"] == 1)
    check("post_step_required", p["post_update_model_selection"]["step_zero_eligible_for_final_model"] is False)
    check("decision_gate", p["post_update_acceptance"]["median_paired_decision_reduction_fraction_min"] == 0.10)
    check("sealed_closed", p["shared_sealed"]["executed_in_step_30_6_rehearsal_training"] is False)
    for relative, expected in p["frozen_source_hashes"].items():
        check(f"source_{relative}", sha256(ROOT / relative) == expected)
    check("tuning_hash", sha256(ROOT / p["rehearsal_tuning"]["path"]) == p["rehearsal_tuning"]["sha256"])
    check("naive_hash", sha256(ROOT / p["naive_lfd_init_ablation"]["path"]) == p["naive_lfd_init_ablation"]["sha256"])
    passed = all(row["passed"] for row in checks)
    out = {"schema": "step_30_6_rehearsal_training_protocol_audit_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "checks": checks}
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_REHEARSAL_TRAINING_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
