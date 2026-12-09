#!/usr/bin/env python3
"""Frozen Step-26.5 GUI/headless consistency remediation contract."""

from __future__ import annotations


PROTOCOL_SCHEMA = "step_26_5_gui_consistency_protocol_v1"
REMOVED_FEATURE = "detector_score"

CONFIRMATORY_CONDITIONS = (
    {
        "condition_id": "gui_confirm_y_pos_0p45_z_pos_0p10",
        "seed": 265201,
        "bay_body_translation_error_mm": [0.0, 0.45, 0.10],
    },
    {
        "condition_id": "gui_confirm_y_pos_0p45_z_neg_0p10",
        "seed": 265202,
        "bay_body_translation_error_mm": [0.0, 0.45, -0.10],
    },
    {
        "condition_id": "gui_confirm_y_neg_0p45_z_pos_0p10",
        "seed": 265203,
        "bay_body_translation_error_mm": [0.0, -0.45, 0.10],
    },
    {
        "condition_id": "gui_confirm_y_neg_0p45_z_neg_0p10",
        "seed": 265204,
        "bay_body_translation_error_mm": [0.0, -0.45, -0.10],
    },
)


def build_protocol() -> dict[str, object]:
    """Return the protocol without reading any new confirmatory outcome."""

    return {
        "schema": PROTOCOL_SCHEMA,
        "date_frozen_before_remediation_training": "2026-08-01",
        "status": "frozen_before_remediation_training_and_new_confirmation",
        "objective": (
            "Remove one renderer-sensitive non-geometric detector ranking score "
            "from the limited learned policy, then independently verify identical "
            "supervised authority behavior in GUI and headless rendering."
        ),
        "scope_of_prior_result": {
            "step_26_4_headless_result_is_immutable": True,
            "step_26_4_claim_remains_headless_only": True,
            "two_observed_gui_rejections_are_development_diagnostics_only": True,
            "diagnostic_runs_may_not_count_as_confirmation": True,
        },
        "diagnosed_domain_shift": {
            "affected_feature": REMOVED_FEATURE,
            "feature_semantics": (
                "connected-component area multiplied by image-center proximity"
            ),
            "geometry_required_for_control": False,
            "observed_geometry_remained_consistent": True,
            "observed_failure": "model_gate_reject:ood_support",
        },
        "frozen_remediation": {
            "method": "retrain_same_deterministic_mlp_ensemble_with_33_feature_allowlist",
            "removed_features": [REMOVED_FEATURE],
            "retained_feature_count": 33,
            "training_rows": (
                "exact Step-25.5 training and validation development boundary; "
                "old Step-25.2 test and all confirmatory rows remain excluded"
            ),
            "gui_diagnostic_labels_used_for_training": False,
            "gui_diagnostic_features_used_for_training": False,
            "new_gui_confirmation_used_for_training_selection_or_calibration": False,
            "threshold_relaxation_allowed": False,
            "score_clipping_or_renderer_specific_override_allowed": False,
        },
        "unchanged_authority_and_safety": {
            "explicit_cli_opt_in_required": True,
            "maximum_learned_control_events_per_run": 1,
            "allowed_axes": ["world_Y", "world_Z"],
            "world_x_or_rotation_authority": False,
            "trajectory_joint_or_contact_authority": False,
            "analytical_supervisor_required": True,
            "model_uncertainty_gate_retained": True,
            "remaining_feature_ood_gate_retained": True,
            "single_axis_and_norm_output_limits_retained": True,
            "collision_clearance_force_and_penetration_gates_unchanged": True,
            "penetration_or_noninterface_contact_allowed": False,
            "new_motion_or_observation_allowed": False,
        },
        "preconfirmation_acceptance": {
            "all_development_accept_rows_must_remain_covered": True,
            "all_development_reject_rows_must_remain_rejected": True,
            "all_eight_model_faults_must_reject_with_zero_output": True,
            "two_gui_diagnostics_must_replay_without_detector_score_ood_rejection": True,
            "analytical_learned_disagreement_mm_max": 0.30,
            "learned_frame_residual_mm_max": 0.20,
        },
        "new_gui_confirmation": {
            "conditions_frozen_before_model_training": True,
            "condition_count": len(CONFIRMATORY_CONDITIONS),
            "arms_per_condition": ["frozen_analytical", "limited_learned"],
            "planned_complete_runs": 2 * len(CONFIRMATORY_CONDITIONS),
            "conditions": [dict(row) for row in CONFIRMATORY_CONDITIONS],
            "normal_speed_step_delay_s": 0.0,
            "full_swap_success_required_per_arm": "4/4",
            "learned_arm_authorization_required": "4/4",
            "learned_control_event_count_required_per_learned_run": 1,
            "unsafe_execution_count_max": 0,
            "preentry_true_yz_error_mm_max": 0.40,
            "paired_preentry_degradation_mm_max": 0.25,
            "same_existing_action_sequence_required": True,
            "new_motion_or_observation_allowed": False,
        },
        "headless_regression": {
            "original_step_26_4_evidence_must_remain_unchanged": True,
            "new_model_must_offline_replay_original_step_26_4_inputs": True,
            "new_model_authorization_required": "4/4",
        },
        "claim_boundary": {
            "may_claim_after_pass": (
                "one-shot supervised learned YZ pre-entry control is consistent "
                "across the tested GUI and headless renderer modes"
            ),
            "may_not_claim": [
                "learning improves full-swap success rate",
                "general renderer invariance",
                "contact-phase learning",
                "reinforcement learning",
                "physical-system success or safety",
            ],
        },
        "learned_output_controls_robot_at_protocol_freeze": False,
        "new_confirmation_opened_at_protocol_freeze": False,
        "video_created": False,
    }


__all__ = [
    "PROTOCOL_SCHEMA",
    "REMOVED_FEATURE",
    "CONFIRMATORY_CONDITIONS",
    "build_protocol",
]
