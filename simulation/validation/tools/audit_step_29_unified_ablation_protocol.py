#!/usr/bin/env python3
"""Audit the frozen Step-29 five-arm protocol before formal GPU execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_29_unified_ablation_protocol.json"
OUTPUT = ROOT / "results/step_29_unified_ablation_protocol_audit.json"
ARMS = {
    "nominal_no_newpack_vision",
    "terminal_single_view_analytic",
    "step26_lfd_limited_closed_loop",
    "step28_6_fixed_three_view_fusion",
    "step28_8_quality_residual",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vectors(path: Path) -> set[tuple[float, ...]]:
    if not path.is_file():
        return set()
    value = json.loads(path.read_text(encoding="utf-8"))
    return {
        tuple(float(row.get("factor_values", {}).get(name, 999.0)) for name in (
            "bay_y_mm", "bay_z_mm", "new_battery_dx_mm", "new_battery_dy_mm",
            "new_battery_yaw_deg", "battery_mass_kg", "friction_scale", "wrist_observation_delay_ms",
        ))
        for row in value.get("conditions", []) if row.get("condition_class") == "supported_joint"
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen audit: {OUTPUT}")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    rows = protocol["conditions"]
    supported = [row for row in rows if row["condition_class"] == "supported_joint"]
    faults = [row for row in rows if row["condition_class"] == "calibration_fault"]
    sampling = protocol["sampling_contract"]
    isolation = protocol["development_isolation"]
    common = protocol["common_system_contract"]
    selection = protocol["completion_and_selection_contract"]
    prior_paths = [path for path in (ROOT / "results").glob("step_*protocol.json") if path != PROTOCOL]
    prior = set().union(*(vectors(path) for path in prior_paths))
    current = vectors(PROTOCOL)
    checks = {
        "schema": protocol.get("schema") == "step_29_unified_system_ablation_protocol_v1",
        "fresh_seed": sampling.get("sampling_seed") == 290501,
        "forty_conditions": len(rows) == 40,
        "two_hundred_runs": sum(len(row["arms"]) for row in rows) == 200 == sampling.get("planned_run_count"),
        "thirty_two_supported": len(supported) == 32,
        "eight_faults": len(faults) == 8,
        "five_exact_arms_every_condition": all(set(row["arms"]) == ARMS and len(row["arms"]) == 5 for row in rows),
        "unique_condition_ids": len({row["condition_id"] for row in rows}) == 40,
        "unique_run_seeds": len({row["run_seed"] for row in rows}) == 40,
        "complete_lhs_strata": all({row["lhs_strata"][name] for row in supported} == set(range(32)) for name in sampling["supported_ranges"]),
        "no_prior_supported_vector_reuse": not bool(current & prior),
        "isolation_frozen": all(isolation.values()) is False and isolation["post_freeze_tuning_forbidden"] is True and isolation["model_refit_after_protocol_freeze_forbidden"] is True,
        "one_frozen_controller": common["same_frozen_controller_source_for_all_arms"] is True,
        "same_mechanics_and_safety": common["same_mechanics_route_force_insertion_and_safety_supervisor"] is True,
        "single_eye_in_hand_camera": common["same_single_eye_in_hand_camera"] is True and common["fixed_camera_control"] is False,
        "old_pack_visual_safety_shared": common["old_pack_precontact_visual_gate_enabled_for_all_arms"] is True and common["old_pack_bay_datum_enabled_for_all_arms"] is True,
        "no_contact_learning_or_online_update": common["contact_phase_visual_control"] is False and common["contact_phase_learning"] is False and common["online_update"] is False and common["reinforcement_learning"] is False,
        "zero_unsafe_frozen": selection["maximum_unsafe_run_count"] == 0,
        "fault_contract_frozen": selection["required_fault_precontact_rejections_per_arm"] == 8,
        "default_eligibility_frozen": selection["minimum_supported_success_count_for_default_eligibility"] == 30 and selection["maximum_success_count_deficit_from_best_for_default_eligibility"] == 1 and selection["minimum_success_wilson_95_lower_for_default_eligibility"] == 0.80,
        "preflight_complete_safe": json.loads((ROOT / protocol["source_locks"]["compatibility_preflight"]["path"]).read_text())["accepted"] is True,
        "raw_unopened": not (ROOT / protocol["raw_output"]).exists(),
        "validation_unopened": not (ROOT / protocol["validation_output"]).exists(),
    }
    for name, item in protocol["source_locks"].items():
        path = ROOT / item["path"]
        checks[f"source_{name}"] = path.is_file() and sha(path) == item["sha256"]
    result = {
        "schema": "step_29_unified_system_ablation_protocol_audit_v1",
        "date": "2026-08-13",
        "protocol_sha256": sha(PROTOCOL),
        "check_count": len(checks),
        "checks": checks,
        "accepted": all(checks.values()),
        "gpu_execution_started": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_29_PROTOCOL_AUDIT: {'PASS' if result['accepted'] else 'FAIL'} ({len(checks)} checks)")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
