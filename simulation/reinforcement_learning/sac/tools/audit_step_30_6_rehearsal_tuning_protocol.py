#!/usr/bin/env python3
"""Audit the bounded demonstration-rehearsal tuning protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_rehearsal_tuning_protocol.json"
OUTPUT = ROOT / "results/step_30_6_rehearsal_tuning_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []
    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})
    check("two_candidates", len(payload["candidates"]) == 2)
    check("new_two_seeds", payload["tuning_seeds"] == [306100, 306101])
    check("post_update_required", payload["post_update_checkpoint_required"] is True)
    check("sealed_closed", payload["shared_sealed_executed"] is False)
    check("naive_hash", sha256(ROOT / payload["naive_lfd_init_preserved"]["path"]) == payload["naive_lfd_init_preserved"]["sha256"])
    protocols = []
    for candidate in payload["candidates"]:
        path = ROOT / candidate["path"]
        check(f"candidate_{candidate['interval']}_hash", sha256(path) == candidate["sha256"])
        protocols.append(json.loads(path.read_text(encoding="utf-8")))
    check("same_streams", protocols[0]["training_condition_streams"] == protocols[1]["training_condition_streams"])
    check("same_training", protocols[0]["training"] == protocols[1]["training"])
    check("same_reward", protocols[0]["reward"] == protocols[1]["reward"])
    check("same_shield", protocols[0]["safety_supervision"] == protocols[1]["safety_supervision"])
    check("only_interval_differs", [row["demo_rehearsal"]["every_sac_updates"] for row in protocols] == [1, 4])
    passed = all(row["passed"] for row in checks)
    result = {"schema": "step_30_6_rehearsal_tuning_protocol_audit_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "checks": checks}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_REHEARSAL_TUNING_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
