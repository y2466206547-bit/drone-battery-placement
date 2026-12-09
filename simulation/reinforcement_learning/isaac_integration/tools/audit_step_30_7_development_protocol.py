#!/usr/bin/env python3
"""Audit the frozen Step-30.7 development protocol before any Isaac run."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_7_development_protocol_v1.json"
OUTPUT = ROOT / "results/step_30_7_development_protocol_v1_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 protocol audit")
    p = json.loads(PROTOCOL.read_text(encoding="utf-8")); checks: list[dict[str, Any]] = []
    def check(name: str, passed: bool) -> None: checks.append({"name": name, "passed": bool(passed)})
    check("frozen", p["status"] == "frozen_before_v1_execution")
    check("twelve_runs", len(p["cases"]) == p["planned_run_count"] == 12)
    check("unique_cases", len({row["case_id"] for row in p["cases"]}) == 12)
    check("paired_supported", all(sum(row["condition_id"] == cid and row["condition_class"] == "supported" for row in p["cases"]) == 2 for cid in {row["condition_id"] for row in p["cases"] if row["condition_class"] == "supported"}))
    check("four_faults", sum(row["condition_class"] == "fault" for row in p["cases"]) == 4)
    check("canonical_seed", p["policy"]["seed"] == 305000)
    check("sealed_not_selection", p["policy"]["shared_sealed_used_for_model_selection_or_tuning"] is False)
    check("parent_unmodified", p["parent_controller"]["modified"] is False)
    check("truth_contract", "no DynamicCuboid pose" in p["observation_contract"]["truth_isolation"])
    check("six_actions", p["action_contract"]["dimension"] == 6 and p["action_contract"]["frequency_hz"] == 10)
    check("shield_final", p["safety"]["parent_geometry_collision_force_and_IK_gates_final_authority"] is True)
    check("no_video", p["video_created"] is False)
    for section in ("parent_controller", "controller", "runner"):
        path = ROOT / p[section]["path"]
        check(f"{section}_exists", path.is_file())
        check(f"{section}_hash", sha256(path) == p[section]["sha256"])
        if path.suffix == ".py":
            try: ast.parse(path.read_text(encoding="utf-8"), filename=str(path)); syntax = True
            except SyntaxError: syntax = False
            check(f"{section}_syntax", syntax)
    for section, key in (("policy", "model_path"), ("vision", "quality_model_path")):
        path = ROOT / p[section][key]
        check(f"{section}_file", path.is_file())
        check(f"{section}_hash", sha256(path) == p[section][key.replace("path", "sha256")])
    check("training_hash", sha256(ROOT / "results/step_30_6_rehearsal_training.json") == p["policy"]["training_result_sha256"])
    check("sealed_hash_read_only", sha256(ROOT / "results/step_30_6_shared_sealed_analysis.json") == p["policy"]["shared_sealed_result_sha256"])
    check("result_absent", not (ROOT / "results/step_30_7_development_v1.json").exists())
    check("raw_absent", not (ROOT / "results/step_30_7_development_raw_v1").exists())
    passed = all(row["passed"] for row in checks)
    out = {"schema":"step_30_7_development_protocol_v1_audit","date":"2026-08-23","passed":passed,"passed_count":sum(row["passed"] for row in checks),"check_count":len(checks),"protocol_sha256":sha256(PROTOCOL),"checks":checks}
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
