#!/usr/bin/env python3
"""Audit all frozen inputs immediately before the one-shot shared-sealed open."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_shared_sealed_protocol.json"
OUTPUT = ROOT / "results/step_30_6_shared_sealed_preopen_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite shared-sealed preopen audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("protocol_frozen", protocol["status"] == "frozen_before_authorized_one_shot_open")
    check("user_authorized", protocol["user_authorization"]["received"] is True)
    for path in [
        ROOT / protocol["outputs"]["open_marker"],
        ROOT / protocol["outputs"]["raw_evaluation"],
        ROOT / protocol["outputs"]["analysis"],
    ]:
        check(f"absent_before_open_{path.name}", not path.exists())

    sealed_path = ROOT / protocol["sealed_cohort"]["path"]
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    check("sealed_file_hash", sha256(sealed_path) == protocol["sealed_cohort"]["file_sha256"])
    check("sealed_canonical_hash", canonical_hash(sealed["conditions"]) == protocol["sealed_cohort"]["canonical_condition_sha256"])
    check("sealed_count", len(sealed["conditions"]) == protocol["sealed_cohort"]["condition_count"] == 40)
    check("sealed_order", [row["condition_id"] for row in sealed["conditions"]] == protocol["sealed_cohort"]["condition_ids_in_frozen_order"])
    check("sealed_status", sealed["status"] == "frozen_unexecuted_until_both_rl_arms_are_frozen")
    check("sealed_unused_for_tuning", sealed["used_for_training_selection_reward_or_thresholds"] is False)

    scratch_protocol = json.loads((ROOT / "results/step_30_5_training_protocol_v4.json").read_text(encoding="utf-8"))
    method_protocol = json.loads((ROOT / "results/step_30_6_rehearsal_training_protocol.json").read_text(encoding="utf-8"))
    check("scratch_protocol_sealed_hash", scratch_protocol["shared_sealed"]["sha256"] == sha256(sealed_path))
    check("method_protocol_sealed_hash", method_protocol["shared_sealed"]["sha256"] == sha256(sealed_path))
    check("scratch_protocol_not_executed", scratch_protocol["shared_sealed"]["executed_in_step_30_5"] is False)
    check("method_protocol_not_executed", method_protocol["shared_sealed"]["executed_in_step_30_6_rehearsal_training"] is False)

    arm_seeds = []
    for arm_name, arm in protocol["arms"].items():
        seeds = []
        check(f"{arm_name}_five_members", len(arm["members"]) == 5)
        for member in arm["members"]:
            model_path = ROOT / member["model_path"]
            seed = int(member["seed"])
            seeds.append(seed)
            check(f"{arm_name}_{seed}_model_exists", model_path.is_file())
            check(f"{arm_name}_{seed}_model_hash", sha256(model_path) == member["model_sha256"])
        arm_seeds.append(seeds)
    check("paired_training_seeds", arm_seeds[0] == arm_seeds[1] == list(range(305000, 305005)))

    for relative, expected in protocol["frozen_source_hashes"].items():
        check(f"source_hash_{relative}", sha256(ROOT / relative) == expected)
    check("calibration_hash", sha256(ROOT / protocol["execution"]["calibration_path"]) == protocol["execution"]["calibration_sha256"])
    check("one_shot", protocol["fairness"]["rerun_after_open"] is False)
    check("no_post_open_tuning", protocol["fairness"]["model_selection_or_tuning_after_open"] is False)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_6_shared_sealed_preopen_audit_v1",
        "date": "2026-08-23",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "sealed_file_sha256": sha256(sealed_path),
        "open_marker_absent_at_audit": not (ROOT / protocol["outputs"]["open_marker"]).exists(),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_SHARED_SEALED_PREOPEN: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
