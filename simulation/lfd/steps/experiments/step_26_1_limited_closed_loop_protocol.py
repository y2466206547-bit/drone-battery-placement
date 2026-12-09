#!/usr/bin/env python3
"""Frozen Step-26.1 contract for the first limited learned-control pilot."""

from __future__ import annotations


PROTOCOL_SCHEMA = "step_26_1_limited_closed_loop_protocol_v1"
MODEL_PATH = "results/step_25_5_remediated_behavior_cloning_model.json"
MODEL_SHA256 = "3b5e53c7494abaa0cf3de29e3d4db91768bab478c3b38f371eb3c35f580419c1"
CONTROLLER_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"

MINIMUM_CONSENSUS_FRAMES = 10
LEARNED_FRAME_RESIDUAL_MAX_MM = 0.20
LEARNED_EXPERT_DISAGREEMENT_MAX_MM = 0.30
LEARNED_SINGLE_AXIS_MAX_MM = 0.90
LEARNED_NORM_MAX_MM = 1.00
CURRENT_CONTROLLER_FINAL_NORM_MAX_MM = 3.00
PREENTRY_TRUE_YZ_ERROR_MAX_MM = 0.40
PAIRED_PREENTRY_DEGRADATION_MAX_MM = 0.25


PILOT_CONDITIONS = (
    {
        "condition_id": "pilot_y_pos_0p50_z_pos_0p12",
        "seed": 260101,
        "bay_body_translation_error_mm": [0.0, 0.50, 0.12],
    },
    {
        "condition_id": "pilot_y_pos_0p50_z_neg_0p12",
        "seed": 260102,
        "bay_body_translation_error_mm": [0.0, 0.50, -0.12],
    },
    {
        "condition_id": "pilot_y_neg_0p50_z_pos_0p12",
        "seed": 260103,
        "bay_body_translation_error_mm": [0.0, -0.50, 0.12],
    },
    {
        "condition_id": "pilot_y_neg_0p50_z_neg_0p12",
        "seed": 260104,
        "bay_body_translation_error_mm": [0.0, -0.50, -0.12],
    },
)


def build_protocol() -> dict[str, object]:
    """Return the deterministic protocol without reading experiment outcomes."""

    return {
        "schema": PROTOCOL_SCHEMA,
        "date_frozen_before_controller_integration": "2026-08-01",
        "status": "frozen_before_learned_control_integration",
        "objective": (
            "Permit one learned world-YZ pre-entry proposal under the frozen "
            "analytical supervisor, outside the bay and before contact."
        ),
        "immutable_inputs": {
            "model_path": MODEL_PATH,
            "model_sha256": MODEL_SHA256,
            "controller_sha256": CONTROLLER_SHA256,
            "step_25_5_result_required": "complete_acceptance_passed",
            "step_25_5_confirmation_required": "PASS",
        },
        "authority": {
            "enabled_by_default": False,
            "explicit_cli_opt_in_required": True,
            "maximum_learned_control_events_per_complete_run": 1,
            "allowed_axes": ["world_Y", "world_Z"],
            "forbidden_axes": ["world_X", "roll", "pitch", "yaw"],
            "allowed_state_boundary": (
                "after observe_empty_bay_route aggregation and before "
                "contact-free pre_entry_align_new"
            ),
            "applies_to": "one frozen pre-entry reference only",
            "disabled_before_state": "force_insert_new",
            "contact_phase_authority": False,
            "old_battery_grasp_authority": False,
            "trajectory_or_joint_authority": False,
            "force_or_admittance_authority": False,
        },
        "supervisory_gate": {
            "analytical_empty_bay_aggregate_must_accept": True,
            "model_must_accept_every_analytical_consensus_inlier": True,
            "minimum_consensus_frames": MINIMUM_CONSENSUS_FRAMES,
            "learned_per_frame_median_residual_mm_max": LEARNED_FRAME_RESIDUAL_MAX_MM,
            "learned_expert_aggregate_disagreement_mm_max": LEARNED_EXPERT_DISAGREEMENT_MAX_MM,
            "learned_single_axis_mm_max": LEARNED_SINGLE_AXIS_MAX_MM,
            "learned_norm_mm_max": LEARNED_NORM_MAX_MM,
            "model_uncertainty_and_ood_limits": "unchanged_from_frozen_model",
            "old_pack_empty_bay_fusion": "unchanged_frozen_step_24_3_mean_fusion",
            "final_fused_correction_norm_mm_max": CURRENT_CONTROLLER_FINAL_NORM_MAX_MM,
            "nonfinite_or_malformed_rejects": True,
        },
        "fallback": {
            "learned_only_gate_rejection": (
                "revoke learned authority and use the exact accepted analytical "
                "empty-bay correction through the frozen controller"
            ),
            "shared_upstream_sensor_or_visual_rejection": (
                "preserve the existing controller fail-closed abort; learned "
                "fallback cannot bypass a shared safety rejection"
            ),
            "fallback_may_change_safety_thresholds": False,
            "fallback_may_add_motion_or_observation": False,
        },
        "offline_preintegration_acceptance": {
            "replay_all_72_step_25_5_confirmatory_rows": True,
            "reconstruct_four_condition_aggregates": True,
            "all_four_condition_aggregates_authorized": True,
            "all_eight_faults_revoke_authority": True,
            "all_eight_faults_output_zero_learned_command": True,
            "controller_files_unchanged": True,
        },
        "paired_gpu_pilot": {
            "condition_count": len(PILOT_CONDITIONS),
            "arms_per_condition": ["frozen_analytical", "limited_learned"],
            "planned_complete_runs": 2 * len(PILOT_CONDITIONS),
            "conditions": [dict(row) for row in PILOT_CONDITIONS],
            "learned_arm_authorization_required": "4/4",
            "full_swap_success_required_per_arm": "4/4",
            "unsafe_execution_count_max": 0,
            "penetration_or_noninterface_contact_allowed": False,
            "preentry_true_yz_error_mm_max": PREENTRY_TRUE_YZ_ERROR_MAX_MM,
            "paired_preentry_degradation_mm_max": PAIRED_PREENTRY_DEGRADATION_MAX_MM,
            "same_existing_action_sequence_required": True,
            "new_motion_or_observation_allowed": False,
            "video_created": False,
        },
        "unchanged_safety": {
            "force_limits": True,
            "clearance_limits": True,
            "collision_and_noninterface_contact_limits": True,
            "outside_mouth_preentry_gate": True,
            "continuous_damped_ik": True,
            "stage_6_hybrid_force_position_insertion": True,
            "penetration_is_absolute_failure": True,
        },
        "claim_boundary": {
            "may_claim_after_pilot_pass": (
                "first supervised one-shot learned YZ pre-entry command completed "
                "safe paired simulation runs"
            ),
            "may_not_claim": [
                "learning improves full-swap success rate",
                "contact-phase learning",
                "reinforcement learning",
                "physical-system success",
                "X or rotational compensation",
                "general learned robot control",
            ],
        },
        "learned_output_controls_robot_at_protocol_freeze": False,
        "controller_modified_at_protocol_freeze": False,
        "video_created": False,
    }


__all__ = [
    "PROTOCOL_SCHEMA",
    "MODEL_PATH",
    "MODEL_SHA256",
    "CONTROLLER_SHA256",
    "PILOT_CONDITIONS",
    "build_protocol",
]
