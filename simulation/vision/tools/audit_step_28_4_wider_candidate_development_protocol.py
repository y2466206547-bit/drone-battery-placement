#!/usr/bin/env python3
"""Independently audit the frozen wider Step-28.4 development protocol."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_4_wider_candidate_development_protocol_v3.json"
OUTPUT = ROOT / "results/step_28_4_wider_candidate_development_protocol_audit_v3.json"
INITIAL_PROTOCOL = ROOT / "results/step_28_4_candidate_development_protocol.json"
FORMAL_PROTOCOL = ROOT / "results/step_28_3_fresh_confirmation_protocol.json"
FAILED_V1_PROTOCOL = ROOT / "results/step_28_4_wider_candidate_development_protocol.json"
FAILED_V2_PROTOCOL = ROOT / "results/step_28_4_wider_candidate_development_protocol_v2.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite protocol audit: {OUTPUT}")
    protocol = load_json(PROTOCOL)
    formal = load_json(FORMAL_PROTOCOL)
    initial = load_json(INITIAL_PROTOCOL)
    conditions = protocol.get("conditions", [])
    supported = [row for row in conditions if row.get("condition_class") == "supported_joint"]
    faults = [row for row in conditions if row.get("condition_class") == "calibration_fault"]
    checks: dict[str, bool] = {}

    def require(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(f"Wider Step-28.4 protocol audit failed: {name}")

    require(
        "schema_and_status",
        protocol.get("schema")
        == "step_28_4_wider_candidate_development_protocol_v3"
        and protocol.get("status") == "frozen_before_wider_gpu_development",
    )
    require("planned_counts", len(conditions) == 20 and len(supported) == 12 and len(faults) == 8)
    require("unique_condition_ids", len({row["condition_id"] for row in conditions}) == 20)
    require("unique_run_seeds", len({row["run_seed"] for row in conditions}) == 20)
    failed_v1 = load_json(FAILED_V1_PROTOCOL)
    failed_v2 = load_json(FAILED_V2_PROTOCOL)
    prior_conditions = [
        *formal.get("conditions", []),
        *initial.get("conditions", []),
        *failed_v1.get("conditions", []),
        *failed_v2.get("conditions", []),
    ]
    prior_ids = {row["condition_id"] for row in prior_conditions}
    prior_seeds = {row["run_seed"] for row in prior_conditions}
    prior_vectors = {tuple(row.get("arguments", [])) for row in prior_conditions}
    require("fresh_condition_ids", not prior_ids.intersection(row["condition_id"] for row in conditions))
    require("fresh_run_seeds", not prior_seeds.intersection(row["run_seed"] for row in conditions))
    require("fresh_argument_vectors", not prior_vectors.intersection(tuple(row["arguments"]) for row in conditions))
    sampling = protocol.get("sampling_contract", {})
    require(
        "sampling_contract",
        sampling.get("sampling_seed") == 284503
        and sampling.get("supported_condition_count") == 12
        and sampling.get("calibration_fault_condition_count") == 8
        and sampling.get("planned_run_count") == 20,
    )
    ranges = sampling.get("supported_ranges", {})
    for factor in ranges:
        values = [float(row["factor_values"][factor]) for row in supported]
        lower, upper = ranges[factor]
        require(f"range_{factor}", all(lower <= value <= upper for value in values))
        require(
            f"lhs_strata_{factor}",
            sorted(int(row["lhs_strata"][factor]) for row in supported)
            == list(range(12)),
        )
    require(
        "yaw_boundary_coverage",
        min(float(row["factor_values"]["new_battery_yaw_deg"]) for row in supported) <= -0.40
        and max(float(row["factor_values"]["new_battery_yaw_deg"]) for row in supported) >= 0.40,
    )
    require(
        "mass_friction_joint_coverage",
        any(
            float(row["factor_values"]["battery_mass_kg"]) >= 0.39
            and float(row["factor_values"]["friction_scale"]) <= 0.95
            for row in supported
        )
        and any(
            float(row["factor_values"]["battery_mass_kg"]) <= 0.345
            and float(row["factor_values"]["friction_scale"]) >= 1.05
            for row in supported
        ),
    )
    require(
        "delay_boundary_coverage",
        min(float(row["factor_values"]["wrist_observation_delay_ms"]) for row in supported) < 10.0
        and max(float(row["factor_values"]["wrist_observation_delay_ms"]) for row in supported) > 90.0,
    )
    require(
        "fault_type_balance",
        Counter(row.get("fault_type") for row in faults)
        == Counter(
            {
                "physical_mount_translation": 2,
                "physical_mount_rotation": 2,
                "reported_hand_eye_translation": 2,
                "reported_hand_eye_rotation": 2,
            }
        ),
    )
    require("supported_expectations", all(row.get("expected") == "safe_full_swap" for row in supported))
    require("fault_expectations", all(row.get("expected") == "safe_precontact_rejection" for row in faults))
    locks = protocol.get("source_locks", {})
    require("all_source_locks_present", len(locks) == 11)
    for name, record in locks.items():
        path = ROOT / record["path"]
        require(f"source_lock_{name}", path.is_file() and sha256(path) == record["sha256"])
    require(
        "root_remains_step_28_3",
        (ROOT / "pick_place_ik.py").read_bytes()
        == (ROOT / "steps/experiments/step_28_3_fresh_confirmation_baseline.py").read_bytes(),
    )
    require(
        "candidate_is_independent",
        (ROOT / "pick_place_ik.py").read_bytes()
        != (ROOT / "steps/experiments/step_28_4_reliability_candidate.py").read_bytes(),
    )
    require("frozen_authority", protocol["frozen_safety_limits"]["raw_fused_y_authority_mm"] == 0.5)
    require("frozen_seat_gate", protocol["frozen_safety_limits"]["seat_yaw_tolerance_deg"] == 0.5)
    require("zero_forbidden_contacts", protocol["frozen_safety_limits"]["all_six_forbidden_contacts_n"] == 0.0)
    require("no_added_motion", not any(protocol["motion_contract"].values()))
    adoption = protocol.get("adoption_gate", {})
    require(
        "adoption_gate",
        adoption.get("required_supported_success_count") == 12
        and adoption.get("required_fault_precontact_rejection_count") == 8
        and adoption.get("candidate_eligible_for_adoption_if_all_gates_pass") is True
        and adoption.get("candidate_adopted_by_protocol_execution_alone") is False
        and adoption.get("step_28_5_confirmation_counts_reuse_these_runs") is False,
    )
    require(
        "outputs_unopened",
        not (ROOT / "results/step_28_4_wider_candidate_development_validation_v3.json").exists()
        and not (ROOT / "results/development_archive/step_28_4_wider_candidate_development_v3_raw").exists(),
    )
    result = {
        "schema": "step_28_4_wider_candidate_development_protocol_audit_v3",
        "date": "2026-08-11",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "accepted": all(checks.values()),
        "check_count": len(checks),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_4_WIDER_PROTOCOL_AUDIT: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
