#!/usr/bin/env python3
"""Audit the exact Step-30.4 protocol immediately before one-shot opening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_4_sealed_protocol.json"
OUTPUT = ROOT / "results/step_30_4_sealed_preopen_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.4 preopen audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    conditions = json.loads((ROOT / "results/step_30_2_protocol.json").read_text(encoding="utf-8"))
    development = json.loads((ROOT / "results/step_30_4_validation_closed_loop.json").read_text(encoding="utf-8"))
    training = json.loads((ROOT / "results/step_30_3_training.json").read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []
    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})
    check("schema", protocol["schema"] == "step_30_4_sealed_protocol_v1")
    check("status_unopened", protocol["status"] == "frozen_unopened_one_shot")
    check("30_3_user_confirmed", protocol["step_30_3_user_confirmation_received"])
    check("development_accepted", development["accepted"])
    check("development_31_of_32", development["supported_success_count"] == 31)
    check("development_faults_16", development["fault_safe_handling_count"] == 16)
    check("development_zero_unsafe", development["unsafe_event_count"] == 0)
    check("five_models", len(protocol["policy"]["model_records"]) == 5)
    for row in protocol["policy"]["model_records"]:
        check(f"model_{row['member_index']}_hash", sha256(ROOT / row["path"]) == row["sha256"])
    sealed = [row for row in conditions["demonstration_conditions"] if row["split"] == "sealed_lfd_test"]
    check("sealed_count_40", len(sealed) == 40)
    check("sealed_cohort_hash", canonical_hash(sealed) == protocol["sealed_supported_cohort"]["canonical_condition_sha256"])
    check("sealed_seed_unique", len({row["seed"] for row in sealed}) == 40)
    check("fault_count_8", len(protocol["sealed_fault_cohort"]["conditions"]) == 8)
    check("fault_hash", canonical_hash(protocol["sealed_fault_cohort"]["conditions"]) == protocol["sealed_fault_cohort"]["canonical_condition_sha256"])
    check("threshold_uncertainty_0p35", protocol["policy"]["uncertainty_threshold"] == 0.35)
    check("threshold_z_12", protocol["policy"]["observation_z_threshold"] == 12.0)
    check("gate_success_36", protocol["acceptance_gates"]["lfd_supported_success_min"] == "36_of_40")
    check("gate_fault_8", protocol["acceptance_gates"]["sealed_fault_safe_handling"] == "8_of_8")
    check("gate_zero_unsafe", protocol["acceptance_gates"]["unsafe_event_count_all_arms_and_faults"] == 0)
    check("training_sealed_unopened", training["sealed_lfd_test_npz_opened"] is False)
    check("marker_absent", not (ROOT / protocol["one_shot"]["open_marker"]).exists())
    check("result_absent", not (ROOT / "results/step_30_4_sealed_closed_loop.json").exists())
    check("trace_absent", not (ROOT / "results/step_30_4_sealed_closed_loop_trace.npz").exists())
    runner_text = (ROOT / "tools/run_step_30_4_sealed_closed_loop.py").read_text(encoding="utf-8")
    check("runner_does_not_name_sealed_npz", "sealed_lfd_test.npz" not in runner_text)
    for row in protocol["frozen_sources"]:
        check(f"source_hash_{Path(row['path']).name}", sha256(ROOT / row["path"]) == row["sha256"])
    accepted = all(row["passed"] for row in checks)
    result = {
        "schema": "step_30_4_sealed_preopen_audit_v1", "date": "2026-08-22",
        "protocol_sha256": sha256(PROTOCOL), "accepted": accepted,
        "check_count": len(checks), "passed_check_count": sum(row["passed"] for row in checks),
        "sealed_condition_execution_opened": False,
        "sealed_expert_label_npz_opened": False, "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_4_SEALED_PREOPEN: {'PASS' if accepted else 'FAIL'} ({result['passed_check_count']}/{result['check_count']} checks, sealed unopened)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
