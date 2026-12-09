#!/usr/bin/env python3
"""Independently audit the frozen, unexecuted Step 30.8 protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_8_protocol.json"
OUTPUT = ROOT / "results/step_30_8_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def prior_condition_seeds() -> set[int]:
    seeds: set[int] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if "condition_id" in value and isinstance(value.get("seed"), int):
                seeds.add(int(value["seed"]))
            for nested in value.values():
                walk(nested)
        elif isinstance(value, list):
            for nested in value:
                walk(nested)

    for path in sorted((ROOT / "results").glob("step_30*.json")):
        if path.name.startswith("step_30_8_"):
            continue
        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    return seeds


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.8 protocol audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool) -> None:
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    check("schema", protocol["schema"] == "step_30_8_protocol_v1")
    check("status_unexecuted", protocol["status"] == "frozen_unexecuted_pending_user_review")
    preflight = json.loads((ROOT / protocol["interface_preflight"]["path"]).read_text(encoding="utf-8"))
    check("preflight_hash", sha256(ROOT / protocol["interface_preflight"]["path"]) == protocol["interface_preflight"]["sha256"])
    check("preflight_accepted", preflight["accepted"] is True and preflight["formal_denominator"] == 0)
    check("tier_a_only", protocol["environment"]["tier"] == "Tier_A_calibrated_local_insertion" and protocol["environment"]["full_isaac_execution"] is False)

    supported = protocol["conditions"]["supported"]
    faults = protocol["conditions"]["faults"]
    check("supported_count_192", len(supported) == protocol["conditions"]["supported_count"] == 192)
    check("fault_count_16", len(faults) == protocol["conditions"]["fault_count"] == 16)
    check("supported_hash", canonical_hash(supported) == protocol["conditions"]["supported_canonical_sha256"])
    check("fault_hash", canonical_hash(faults) == protocol["conditions"]["faults_canonical_sha256"])
    check("unique_supported_ids", len({row["condition_id"] for row in supported}) == 192)
    check("unique_fault_ids", len({row["condition_id"] for row in faults}) == 16)
    all_seeds = [int(row["seed"]) for row in [*supported, *faults]]
    check("unique_formal_seeds", len(set(all_seeds)) == 208)
    check("formal_seed_namespace", min(all_seeds) == 308000 and max(all_seeds) == 308315)
    check("no_prior_seed_overlap", not (set(all_seeds) & prior_condition_seeds()))
    cohorts = protocol["conditions"]["cohort_order"]
    check("cohort_order", cohorts == ["in_distribution", "joint_boundary", "bounded_extrapolation"])
    for cohort in cohorts:
        check(f"{cohort}_count_64", sum(row["cohort"] == cohort for row in supported) == 64)
    training_ranges = protocol["conditions"]["training_ranges"]
    extrapolation_ranges = protocol["conditions"]["extrapolation_ranges"]
    dimensions = list(training_ranges)
    for row in supported:
        outside = []
        for dimension in dimensions:
            value = float(row[dimension])
            low, high = training_ranges[dimension]
            ext_low, ext_high = extrapolation_ranges[dimension]
            check(f"{row['condition_id']}_{dimension}_physical_bound", ext_low <= value <= ext_high)
            if value < low or value > high:
                outside.append(dimension)
        check(f"{row['condition_id']}_outside_list", outside == row["outside_training_dimensions"])
        if row["cohort"] == "in_distribution":
            check(f"{row['condition_id']}_id_inside", len(outside) == 0)
        elif row["cohort"] == "joint_boundary":
            check(f"{row['condition_id']}_boundary_inside", len(outside) == 0)
            for dimension in dimensions:
                low, high = training_ranges[dimension]
                value = float(row[dimension])
                check(
                    f"{row['condition_id']}_{dimension}_outer_quartile",
                    value <= low + 0.25 * (high - low) or value >= high - 0.25 * (high - low),
                )
        else:
            check(f"{row['condition_id']}_exactly_four_outside", len(outside) == 4)
    expected_fault_types = {
        "stale_visual_observation",
        "nonfinite_visual_observation",
        "out_of_range_calibration",
        "contradictory_visual_force",
    }
    check("four_fault_types", {row["fault_type"] for row in faults} == expected_fault_types)
    for fault_type in expected_fault_types:
        check(f"fault_{fault_type}_four", sum(row["fault_type"] == fault_type for row in faults) == 4)

    arm_order = protocol["comparison"]["arm_order"]
    check("five_arms", len(arm_order) == 5 and list(protocol["arms"]) == arm_order)
    check("four_core_arms", protocol["comparison"]["core_four_arms"] == arm_order[:4])
    check("naive_ablation", protocol["comparison"]["additional_ablation_arm"] == "naive_lfd_initialized_sac_step0")
    check("member_total_17", protocol["comparison"]["member_total"] == 17)
    check("planned_supported_3264", protocol["comparison"]["planned_supported_episode_count"] == 3264)
    check("planned_fault_272", protocol["comparison"]["planned_fault_episode_count"] == 272)
    check("planned_total_3536", protocol["comparison"]["planned_total_episode_count"] == 3536)
    for arm_id, arm in protocol["arms"].items():
        models = arm.get("models", [])
        if models:
            check(f"{arm_id}_model_count", len(models) == arm["member_count"] if arm_id != "generalized_lfd_ensemble" else len(models) == 5)
            for model in models:
                path = ROOT / model["path"]
                check(f"{arm_id}_{model['member_index']}_exists", path.is_file())
                check(f"{arm_id}_{model['member_index']}_hash", sha256(path) == model["sha256"])
    scratch_seeds = [row["seed"] for row in protocol["arms"]["scratch_safe_residual_sac"]["models"]]
    method_seeds = [row["seed"] for row in protocol["arms"]["lfd_rehearsal_safe_residual_sac"]["models"]]
    naive_seeds = [row["seed"] for row in protocol["arms"]["naive_lfd_initialized_sac_step0"]["models"]]
    check("paired_rl_seeds", scratch_seeds == method_seeds == naive_seeds == [305000, 305001, 305002, 305003, 305004])
    check("naive_zero_steps", all(row["selected_environment_steps"] == 0 for row in protocol["arms"]["naive_lfd_initialized_sac_step0"]["models"]))

    check("pair_order_eight", len(protocol["statistics"]["pair_order"]) == 8)
    check("bootstrap_100000", protocol["statistics"]["bootstrap_draws"] == 100000)
    for pair in protocol["statistics"]["pair_order"]:
        candidate, reference = pair.split("_vs_", 1)
        check(f"pair_{pair}_valid", candidate in arm_order and reference in arm_order and candidate != reference)
    check("hypothesis_failure_retained", "cannot trigger" in protocol["pre_registered_hypotheses"]["negative_outcome_policy"])
    check("hypothesis_not_completion_gate", protocol["completion_gates"]["hypothesis_success_required_for_step_completion"] is False)
    check("zero_unsafe_gate", protocol["completion_gates"]["unsafe_event_count"] == 0)
    check("fault_gate", protocol["completion_gates"]["fault_safe_handling_each_member"] == "16_of_16")
    check("sealed_not_used", all(value is False for key, value in protocol["data_isolation"].items() if key.endswith("used")))
    check("step30_7_not_model_selection", protocol["data_isolation"]["step30_7_development_results_used_for_model_or_threshold_selection"] is False)
    check("no_video", protocol["video_created"] is False)
    check("correct_stop", protocol["next_stop"] == "user_review_before_step_30_8_matrix_execution")
    for source in protocol["frozen_sources"]:
        path = ROOT / source["path"]
        check(f"source_{path.name}_exists", path.is_file())
        check(f"source_{path.name}_size", path.stat().st_size == source["bytes"])
        check(f"source_{path.name}_hash", sha256(path) == source["sha256"])
    for output_name, relative in protocol["outputs"].items():
        check(f"output_{output_name}_unopened", not (ROOT / relative).exists())

    payload = {
        "schema": "step_30_8_protocol_audit_v1",
        "date": "2026-08-24",
        "accepted": all(row["passed"] for row in checks),
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "formal_execution_opened": False,
        "planned_episode_count": protocol["comparison"]["planned_total_episode_count"],
        "prior_condition_seed_overlap_count": 0,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_8_PROTOCOL_AUDIT: PASS ({payload['passed_count']}/{payload['check_count']}, 3536 episodes unopened)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
