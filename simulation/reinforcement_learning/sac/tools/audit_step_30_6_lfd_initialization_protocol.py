#!/usr/bin/env python3
"""Audit the frozen Step-30.6 LfD initialization protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_lfd_initialization_protocol.json"
OUTPUT = ROOT / "results/step_30_6_lfd_initialization_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []
    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})
    check("five_members", len(protocol["member_mapping"]) == 5)
    check("paired_seeds", [row["paired_rl_seed"] for row in protocol["member_mapping"]] == list(range(305000, 305005)))
    check("mean_only", all(protocol["transfer_scope"][key] is False for key in ("log_std_head", "critics", "target_critics", "entropy_temperature")))
    check("shared_sealed_closed", protocol["data"]["step_30_5_30_6_shared_sealed_opened"] is False)
    check("lfd_sealed_closed", protocol["data"]["sealed_lfd_test_opened"] is False)
    for row in (protocol["data"]["train"], protocol["data"]["validation"], protocol["normalization"], *protocol["sources"]):
        check(f"hash_{row['path']}", sha256(ROOT / row["path"]) == row["sha256"])
    for member in protocol["member_mapping"]:
        row = member["lfd_member"]
        check(f"hash_{row['path']}", sha256(ROOT / row["path"]) == row["sha256"])
    passed = all(row["passed"] for row in checks)
    payload = {"schema": "step_30_6_lfd_initialization_protocol_audit_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "checks": checks}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_LFD_INITIALIZATION_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
