#!/usr/bin/env python3
"""Independently audit the Step-26.1 protocol before integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_1_limited_closed_loop_protocol import (
    CONTROLLER_SHA256,
    MODEL_SHA256,
    PILOT_CONDITIONS,
    PROTOCOL_SCHEMA,
)


RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_1_limited_closed_loop_protocol.json"
OUTPUT = RESULTS / "step_26_1_protocol_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    protocol = load_json(PROTOCOL)
    step_25_5 = load_json(RESULTS / "step_25_5_result_manifest.json")
    confirmation = load_json(RESULTS / "step_25_5_confirmatory_evaluation.json")
    authority = protocol["authority"]
    gate = protocol["supervisory_gate"]
    fallback = protocol["fallback"]
    pilot = protocol["paired_gpu_pilot"]
    unchanged = protocol["unchanged_safety"]

    require(protocol["schema"] == PROTOCOL_SCHEMA, "schema")
    require(protocol["status"] == "frozen_before_learned_control_integration", "preintegration_status")
    require(step_25_5["status"] == "complete_acceptance_passed", "step_25_5_pass")
    require(confirmation["result"] == "PASS", "confirmation_pass")
    require(confirmation["confirmatory_opening"]["opening_count"] == 1, "confirmation_opened_once")
    require(not confirmation["confirmatory_opening"]["post_confirmation_training_selection_calibration_or_threshold_tuning"], "no_post_confirmation_tuning")
    require(sha256(RESULTS / "step_25_5_remediated_behavior_cloning_model.json") == MODEL_SHA256, "model_hash")
    require(protocol["immutable_inputs"]["model_sha256"] == MODEL_SHA256, "protocol_model_hash")
    require(protocol["immutable_inputs"]["step_25_5_confirmatory_evaluation_sha256"] == sha256(RESULTS / "step_25_5_confirmatory_evaluation.json"), "confirmation_hash")
    require(protocol["immutable_inputs"]["old_step_25_4_evaluation_sha256"] == sha256(RESULTS / "step_25_4_sealed_evaluation.json"), "old_test_hash")
    controller_paths = [
        ROOT / "steps/stage_07_eye_in_hand_visual_preentry.py",
        ROOT / "steps/experiments/step_24_4_precontact_damped_ik_candidate.py",
    ]
    require(len({sha256(path) for path in controller_paths}) == 1, "controller_triple_equal")
    require(sha256(controller_paths[0]) == CONTROLLER_SHA256, "controller_frozen")

    require(not authority["enabled_by_default"], "disabled_by_default")
    require(authority["explicit_cli_opt_in_required"], "explicit_opt_in")
    require(authority["maximum_learned_control_events_per_complete_run"] == 1, "one_event")
    require(authority["allowed_axes"] == ["world_Y", "world_Z"], "only_yz")
    require(set(authority["forbidden_axes"]) == {"world_X", "roll", "pitch", "yaw"}, "x_rotation_forbidden")
    require(authority["applies_to"] == "one frozen pre-entry reference only", "reference_only")
    require(authority["disabled_before_state"] == "force_insert_new", "disabled_before_contact")
    require(not authority["contact_phase_authority"], "no_contact_authority")
    require(not authority["old_battery_grasp_authority"], "no_old_grasp_authority")
    require(not authority["trajectory_or_joint_authority"], "no_trajectory_authority")
    require(not authority["force_or_admittance_authority"], "no_force_authority")

    require(gate["analytical_empty_bay_aggregate_must_accept"], "analytical_supervisor")
    require(gate["model_must_accept_every_analytical_consensus_inlier"], "all_consensus_model_accept")
    require(gate["minimum_consensus_frames"] == 10, "ten_frames")
    require(gate["learned_per_frame_median_residual_mm_max"] == 0.20, "learned_consensus_limit")
    require(gate["learned_expert_aggregate_disagreement_mm_max"] == 0.30, "expert_disagreement_limit")
    require(gate["learned_single_axis_mm_max"] == 0.90, "strict_axis_limit")
    require(gate["learned_norm_mm_max"] == 1.00, "strict_norm_limit")
    require(gate["final_fused_correction_norm_mm_max"] == 3.00, "existing_final_limit")
    require(gate["nonfinite_or_malformed_rejects"], "malformed_rejects")

    require("revoke learned authority" in fallback["learned_only_gate_rejection"], "learned_rejection_fallback")
    require("fail-closed abort" in fallback["shared_upstream_sensor_or_visual_rejection"], "shared_rejection_abort")
    require(not fallback["fallback_may_change_safety_thresholds"], "fallback_no_threshold_change")
    require(not fallback["fallback_may_add_motion_or_observation"], "fallback_no_motion")

    require(pilot["condition_count"] == len(PILOT_CONDITIONS) == 4, "four_pilot_conditions")
    require(pilot["planned_complete_runs"] == 8, "eight_paired_runs")
    require(pilot["arms_per_condition"] == ["frozen_analytical", "limited_learned"], "paired_arms")
    require(len({row["condition_id"] for row in pilot["conditions"]}) == 4, "unique_condition_ids")
    require(len({row["seed"] for row in pilot["conditions"]}) == 4, "unique_seeds")
    require({tuple(row["bay_body_translation_error_mm"]) for row in pilot["conditions"]} == {tuple(row["bay_body_translation_error_mm"]) for row in PILOT_CONDITIONS}, "frozen_perturbations")
    require(pilot["learned_arm_authorization_required"] == "4/4", "four_authorizations")
    require(pilot["full_swap_success_required_per_arm"] == "4/4", "full_success_both_arms")
    require(pilot["unsafe_execution_count_max"] == 0, "zero_unsafe")
    require(not pilot["penetration_or_noninterface_contact_allowed"], "penetration_forbidden")
    require(pilot["preentry_true_yz_error_mm_max"] == 0.40, "preentry_error_limit")
    require(pilot["paired_preentry_degradation_mm_max"] == 0.25, "paired_degradation_limit")
    require(pilot["same_existing_action_sequence_required"], "same_actions")
    require(not pilot["new_motion_or_observation_allowed"], "no_new_motion")
    require(not pilot["video_created"], "no_video")
    require(all(unchanged.values()), "all_safety_boundaries_unchanged")
    require(not protocol["learned_output_controls_robot_at_protocol_freeze"], "zero_control_at_freeze")
    require(not protocol["controller_modified_at_protocol_freeze"], "controller_unmodified_at_freeze")
    require(not protocol["video_created"], "protocol_no_video")

    result = {
        "schema": "step_26_1_limited_closed_loop_protocol_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "model_sha256": MODEL_SHA256,
        "controller_sha256": CONTROLLER_SHA256,
        "learned_output_controls_robot": False,
        "controller_modified": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_26_1_PROTOCOL_EVALUATION: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
