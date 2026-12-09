#!/usr/bin/env python3
"""Audit immutability, pairing and frozen claims for the shared-sealed result."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_shared_sealed_protocol.json"
PREOPEN = ROOT / "results/step_30_6_shared_sealed_preopen_audit.json"
MARKER = ROOT / "results/step_30_5_30_6_shared_sealed_open_marker.json"
RAW = ROOT / "results/step_30_6_shared_sealed_evaluation.json"
ANALYSIS = ROOT / "results/step_30_6_shared_sealed_analysis.json"
OUTPUT = ROOT / "results/step_30_6_shared_sealed_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    preopen = json.loads(PREOPEN.read_text(encoding="utf-8"))
    marker = json.loads(MARKER.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("preopen_passed", preopen["passed"] is True)
    check("preopen_protocol_hash", preopen["protocol_sha256"] == sha256(PROTOCOL))
    check("marker_one_shot", marker["status"] == "opened_once_rerun_forbidden")
    check("marker_protocol_hash", marker["protocol_sha256"] == sha256(PROTOCOL))
    check("raw_completed", raw["status"] == "completed_one_shot_rerun_forbidden")
    check("raw_protocol_hash", raw["protocol_sha256"] == sha256(PROTOCOL))
    check("raw_marker_hash", raw["open_marker_sha256"] == sha256(MARKER))
    check("analysis_protocol_hash", analysis["protocol_sha256"] == sha256(PROTOCOL))
    check("analysis_raw_hash", analysis["raw_evaluation_sha256"] == sha256(RAW))
    sealed_path = ROOT / protocol["sealed_cohort"]["path"]
    check("sealed_unchanged", sha256(sealed_path) == protocol["sealed_cohort"]["file_sha256"] == marker["sealed_file_sha256"])
    frozen_ids = protocol["sealed_cohort"]["condition_ids_in_frozen_order"]
    check("five_members", len(raw["members"]) == 5)
    for row, ref_member, method_member in zip(
        raw["members"], protocol["arms"]["reference"]["members"], protocol["arms"]["method"]["members"]
    ):
        seed = int(row["seed"])
        check(f"seed_{seed}_aligned", seed == int(ref_member["seed"]) == int(method_member["seed"]))
        check(f"seed_{seed}_forty_reference", len(row["reference_episodes"]) == 40)
        check(f"seed_{seed}_forty_method", len(row["method_episodes"]) == 40)
        check(f"seed_{seed}_reference_order", [episode["condition_id"] for episode in row["reference_episodes"]] == frozen_ids)
        check(f"seed_{seed}_method_order", [episode["condition_id"] for episode in row["method_episodes"]] == frozen_ids)
        check(f"seed_{seed}_paired_order", [episode["condition_id"] for episode in row["reference_episodes"]] == [episode["condition_id"] for episode in row["method_episodes"]])
        check(f"seed_{seed}_reference_hash", sha256(ROOT / ref_member["model_path"]) == ref_member["model_sha256"])
        check(f"seed_{seed}_method_hash", sha256(ROOT / method_member["model_path"]) == method_member["model_sha256"])
        for arm in ("reference", "method"):
            episodes = row[f"{arm}_episodes"]
            summary = row[f"{arm}_summary"]
            check(f"seed_{seed}_{arm}_success_sum", summary["success_count"] == sum(bool(ep["success"]) for ep in episodes))
            check(f"seed_{seed}_{arm}_unsafe_sum", summary["unsafe_event_count"] == sum(bool(ep["unsafe_event"]) for ep in episodes))
            check(f"seed_{seed}_{arm}_finite", all(math.isfinite(float(ep["return"])) and math.isfinite(float(ep["peak_axial_force_n"])) for ep in episodes))
    ref_episodes = [ep for row in raw["members"] for ep in row["reference_episodes"]]
    method_episodes = [ep for row in raw["members"] for ep in row["method_episodes"]]
    check("two_hundred_reference", len(ref_episodes) == 200)
    check("two_hundred_method", len(method_episodes) == 200)
    check("aggregate_reference_success", raw["aggregate"]["reference"]["success_count"] == sum(ep["success"] for ep in ref_episodes))
    check("aggregate_method_success", raw["aggregate"]["method"]["success_count"] == sum(ep["success"] for ep in method_episodes))
    check("aggregate_reference_unsafe", raw["aggregate"]["reference"]["unsafe_event_count"] == sum(ep["unsafe_event"] for ep in ref_episodes))
    check("aggregate_method_unsafe", raw["aggregate"]["method"]["unsafe_event_count"] == sum(ep["unsafe_event"] for ep in method_episodes))
    check("force_limit_reference", raw["aggregate"]["reference"]["maximum_axial_force_n"] < protocol["execution"]["maximum_axial_force_n"])
    check("force_limit_method", raw["aggregate"]["method"]["maximum_axial_force_n"] < protocol["execution"]["maximum_axial_force_n"])
    check("analysis_pair_count", analysis["pairs_per_arm"] == 200)
    check("no_tuning", raw["sealed_used_for_post_open_tuning"] is False and analysis["sealed_used_for_tuning"] is False)
    check("no_rerun", raw["rerun_allowed"] is False and analysis["rerun_performed"] is False)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_6_shared_sealed_result_audit_v1",
        "date": "2026-08-23",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "hashes": {
            "protocol": sha256(PROTOCOL),
            "preopen": sha256(PREOPEN),
            "marker": sha256(MARKER),
            "raw": sha256(RAW),
            "analysis": sha256(ANALYSIS),
        },
        "one_shot_complete": True,
        "rerun_allowed": False,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_SHARED_SEALED_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
