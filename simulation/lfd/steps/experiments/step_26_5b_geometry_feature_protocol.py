#!/usr/bin/env python3
"""Frozen Step-26.5 revised geometry-only feature remediation contract."""

from __future__ import annotations

from steps.experiments.step_26_5_gui_consistency_protocol import (
    CONFIRMATORY_CONDITIONS,
)


PROTOCOL_SCHEMA = "step_26_5_geometry_feature_protocol_v1"
REMOVED_FEATURES = (
    "detector_area_px",
    "detector_bbox_aspect",
    "detector_centroid_u_px",
    "detector_centroid_v_px",
    "detector_median_depth_m",
    "detector_score",
    "detector_candidate_count",
)


def build_protocol() -> dict[str, object]:
    """Return the revised protocol without reading new confirmation outcomes."""

    return {
        "schema": PROTOCOL_SCHEMA,
        "date_frozen_before_revised_training": "2026-08-01",
        "status": "frozen_before_revised_training_and_new_confirmation",
        "supersedes_remediation_method_only": "step_26_5_gui_consistency_protocol_v1",
        "unchanged_confirmation_conditions": [
            dict(row) for row in CONFIRMATORY_CONDITIONS
        ],
        "first_remediation": {
            "result": "FAIL_DEVELOPMENT_ONLY",
            "removed_only_detector_score": True,
            "new_confirmation_opened": False,
            "candidate_adopted_for_control": False,
        },
        "revised_remediation": {
            "method": "retrain_same_deterministic_mlp_ensemble_with_geometry_temporal_allowlist",
            "removed_features": list(REMOVED_FEATURES),
            "retained_feature_count": 27,
            "rationale": (
                "The seven fields describe connected-component appearance, "
                "ranking, or coarse diagnostic shape. They do not enter the "
                "subpixel rim-center ray/plane geometric estimate used by the "
                "controller and vary with renderer exposure and segmentation."
            ),
            "retained_geometric_information": [
                "reported camera pose",
                "valid depth fraction",
                "ray-plane distance scale",
                "subpixel refined rim center",
                "spatial and temporal safety gates",
            ],
            "training_boundary_unchanged": True,
            "old_test_or_confirmatory_data_used": False,
            "gui_development_features_or_labels_used_for_training": False,
            "threshold_relaxation_allowed": False,
            "feature_clipping_allowed": False,
            "renderer_specific_override_allowed": False,
        },
        "development_selection": {
            "two_existing_gui_diagnostics_may_be_used": True,
            "purpose": "development-only cross-renderer replay before confirmation",
            "both_must_authorize": True,
            "all_consensus_frames_must_pass_model_gates": True,
            "new_confirmation_may_not_be_opened_until_pass": True,
        },
        "unchanged_safety_and_authority": {
            "analytical_supervisor_required": True,
            "maximum_learned_control_events_per_run": 1,
            "allowed_axes": ["world_Y", "world_Z"],
            "world_x_rotation_trajectory_joint_contact_authority": False,
            "uncertainty_ood_and_output_gates_retained_on_allowlisted_features": True,
            "collision_clearance_force_and_penetration_gates_unchanged": True,
            "penetration_or_noninterface_contact_allowed": False,
            "new_motion_or_observation_allowed": False,
        },
        "new_gui_confirmation": {
            "conditions": [dict(row) for row in CONFIRMATORY_CONDITIONS],
            "arms_per_condition": ["frozen_analytical", "limited_learned"],
            "planned_complete_runs": 8,
            "normal_speed_step_delay_s": 0.0,
            "full_swap_success_required_per_arm": "4/4",
            "learned_authorization_required": "4/4",
            "unsafe_execution_count_max": 0,
            "paired_preentry_degradation_mm_max": 0.25,
            "same_existing_action_sequence_required": True,
        },
        "new_confirmation_opened_at_freeze": False,
        "learned_output_controls_robot_at_freeze": False,
        "video_created": False,
    }


__all__ = ["PROTOCOL_SCHEMA", "REMOVED_FEATURES", "build_protocol"]
