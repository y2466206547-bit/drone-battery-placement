#!/usr/bin/env python3
"""Audit Step-28.9 before any formal GPU execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_9_fresh_confirmation_protocol.json"
OUTPUT = ROOT / "results/step_28_9_fresh_confirmation_protocol_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vectors(path: Path) -> set[tuple[float, ...]]:
    if not path.is_file():
        return set()
    value = json.loads(path.read_text(encoding="utf-8"))
    rows = value.get("conditions", [])
    return {
        tuple(float(row.get("factor_values", {}).get(name, 999.0)) for name in (
            "bay_y_mm", "bay_z_mm", "new_battery_dx_mm", "new_battery_dy_mm",
            "new_battery_yaw_deg", "battery_mass_kg", "friction_scale",
            "wrist_observation_delay_ms",
        ))
        for row in rows
        if row.get("condition_class") == "supported_joint"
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
    contract = protocol["candidate_contract"]
    thresholds = protocol["acceptance_thresholds"]
    current = vectors(PROTOCOL)
    prior_paths = (
        "results/step_28_3_fresh_confirmation_protocol.json",
        "results/step_28_5_fresh_confirmation_protocol.json",
        "results/step_28_6_late_view_fusion_development_protocol.json",
        "results/step_28_6_late_view_fusion_wider_adoption_protocol.json",
        "results/step_28_7_fresh_confirmation_protocol.json",
        "results/step_28_8_quality_residual_development_protocol.json",
        "results/step_28_8_quality_residual_wider_adoption_protocol.json",
    )
    prior = set().union(*(vectors(ROOT / item) for item in prior_paths))
    checks = {
        "schema": protocol.get("schema") == "step_28_9_fresh_post_adoption_confirmation_protocol_v1",
        "fresh_seed": sampling.get("sampling_seed") == 289501,
        "sixty_four_conditions": len(rows) == 64,
        "one_hundred_twenty_eight_runs": sum(len(row["arms"]) for row in rows) == 128 == sampling.get("planned_run_count"),
        "forty_eight_paired_supported": len(supported) == 48 and all(len(row["arms"]) == 2 for row in supported),
        "sixteen_paired_faults": len(faults) == 16 and all(len(row["arms"]) == 2 for row in faults),
        "unique_condition_ids": len({row["condition_id"] for row in rows}) == 64,
        "unique_run_seeds": len({row["run_seed"] for row in rows}) == 64,
        "complete_lhs_strata": all({row["lhs_strata"][name] for row in supported} == set(range(48)) for name in sampling["supported_ranges"]),
        "no_prior_supported_vector_reuse": not bool(current & prior),
        "isolation_frozen": isolation["sampling_seed_previously_used"] is False and isolation["step_28_3_through_28_8_conditions_reused"] is False and isolation["development_or_adoption_runs_enter_confirmation_denominator"] is False and isolation["post_confirmation_tuning_forbidden"] is True and isolation["model_refit_after_protocol_freeze_forbidden"] is True,
        "bounded_residual": contract["maximum_fixed_fusion_residual_mm"] == 0.15 and contract["source_hull_margin_mm"] == 0.05,
        "old_pack_unchanged": contract["old_pack_control_unchanged"] is True,
        "new_pack_y_only": contract["new_pack_contact_free_preentry_y_only"] is True and contract["visual_z_authority"] is False,
        "no_new_motion_or_contact_vision": contract["new_motion_or_contact_vision"] is False,
        "safety_thresholds_unchanged": contract["safety_thresholds_unchanged"] is True,
        "zero_unsafe_frozen": thresholds["maximum_unsafe_run_count"] == 0 and thresholds["maximum_forbidden_contact_force_n"] == 0.0,
        "success_thresholds_frozen": thresholds["minimum_candidate_supported_success_count"] == 45 and thresholds["minimum_candidate_success_wilson_95_lower"] == 0.80,
        "precision_thresholds_frozen": thresholds["maximum_candidate_median_preentry_error_mm"] == 0.15 and thresholds["maximum_candidate_p95_preentry_error_mm"] == 0.20 and thresholds["maximum_candidate_preentry_error_mm"] == 0.30,
        "paired_thresholds_frozen": thresholds["minimum_median_paired_preentry_improvement_mm"] == 0.01 and thresholds["minimum_positive_paired_improvement_count"] == 36 and thresholds["maximum_negative_paired_improvement_count"] == 12,
        "fault_thresholds_frozen": thresholds["required_candidate_calibration_fault_precontact_rejections"] == 16 and thresholds["required_control_calibration_fault_precontact_rejections"] == 16,
        "raw_unopened": not (ROOT / protocol["raw_output"]).exists(),
        "validation_unopened": not (ROOT / protocol["validation_output"]).exists(),
    }
    for name, item in protocol["source_locks"].items():
        path = ROOT / item["path"]
        checks[f"source_{name}"] = path.is_file() and sha(path) == item["sha256"]
    result = {
        "schema": "step_28_9_fresh_post_adoption_confirmation_protocol_audit_v1",
        "date": "2026-08-13",
        "protocol_sha256": sha(PROTOCOL),
        "check_count": len(checks),
        "checks": checks,
        "accepted": all(checks.values()),
        "gpu_execution_started": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_9_PROTOCOL_AUDIT: {'PASS' if result['accepted'] else 'FAIL'} ({len(checks)} checks)")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
