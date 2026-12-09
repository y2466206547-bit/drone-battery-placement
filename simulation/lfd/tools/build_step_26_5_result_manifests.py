#!/usr/bin/env python3
"""Build the three formal Step-26.5/Step-26 closeout manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(paths: list[str]) -> dict[str, str]:
    value = {}
    for relative in paths:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        value[relative] = sha256(path)
    return value


def write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


DOCS = [
    "README.md",
    "PROJECT_STATUS.md",
    "PAPER_LOGIC.md",
    "RESEARCH_ROADMAP.md",
    "steps/README.md",
    "results/project_maintenance_history.md",
    "results/frozen_reusable_work_index.md",
    "project_documents/README.md",
    "results/step_26_definition.md",
    "tools/audit_current_project_sync.py",
]
CODE = [
    "pick_place_ik.py",
    "steps/stage_07_eye_in_hand_visual_preentry.py",
    "steps/experiments/step_24_4_precontact_damped_ik_candidate.py",
    "steps/experiments/step_26_1_limited_closed_loop_protocol.py",
    "steps/experiments/step_26_2_limited_preentry_arbiter.py",
    "steps/experiments/step_26_3_limited_learned_preentry_candidate.py",
    "steps/experiments/step_26_5_gui_consistency_protocol.py",
    "steps/experiments/step_26_5b_geometry_feature_protocol.py",
    "steps/experiments/step_26_5c_geometry_model_freeze.py",
    "tools/freeze_step_26_5_gui_consistency_protocol.py",
    "tools/freeze_step_26_5b_geometry_feature_protocol.py",
    "tools/train_step_26_5_renderer_stable_model.py",
    "tools/train_step_26_5_geometry_model.py",
    "tools/evaluate_step_26_5_preconfirmation.py",
    "tools/evaluate_step_26_5_geometry_preconfirmation.py",
    "tools/step_26_3_runtime_limited_control.py",
    "tools/run_step_26_5_gui_paired_confirmation.py",
    "tools/evaluate_step_26_5_gui_development.py",
    "tools/evaluate_step_26_5_gui_confirmation.py",
    "tools/build_step_26_5_result_manifests.py",
]
EVIDENCE = [
    "results/step_26_4_paired_gpu_run_manifest.json",
    "results/step_26_4_paired_gpu_evaluation.json",
    "results/step_26_5_gui_consistency_protocol.json",
    "results/step_26_5_gui_domain_diagnostic.json",
    "results/step_26_5_first_remediation_development_evaluation.json",
    "results/step_26_5_renderer_stable_behavior_cloning_model.json",
    "results/step_26_5_training_evaluation.json",
    "results/step_26_5_geometry_feature_protocol.json",
    "results/step_26_5_geometry_behavior_cloning_model.json",
    "results/step_26_5_geometry_training_evaluation.json",
    "results/step_26_5_geometry_preconfirmation_evaluation.json",
    "results/step_26_5_gui_integration_development_manifest.json",
    "results/step_26_5_gui_development_evaluation.json",
    "results/step_26_5_gui_confirmatory_seal.json",
    "results/step_26_5_gui_confirmatory_run_manifest.json",
    "results/step_26_5_gui_confirmatory_evaluation.json",
    "results/step_26_5_gui_confirmatory_summary.md",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-document-hashes",
        action="store_true",
        help="Rebuild the chained manifests after synchronized living-document updates",
    )
    args = parser.parse_args()
    result_path = RESULTS / "step_26_5_result_manifest.json"
    definition_path = RESULTS / "step_26_definition_manifest.json"
    closeout_path = RESULTS / "step_26_closeout_manifest.json"
    if (result_path.exists() or closeout_path.exists()) and not args.refresh_document_hashes:
        raise FileExistsError("Refusing to overwrite Step-26.5 formal manifests")
    evaluation = json.loads((RESULTS / "step_26_5_gui_confirmatory_evaluation.json").read_text(encoding="utf-8"))
    result = {
        "stage": "supervised_limited_learned_control",
        "step": "26.5",
        "status": "complete_gui_headless_consistency_passed",
        "date": "2026-08-01",
        "first_remediation_development_result": "FAIL_DEVELOPMENT_ONLY",
        "retained_geometry_temporal_feature_count": 27,
        "preconfirmation_check_count": 918,
        "gui_development_check_count": 44,
        "gui_confirmatory_check_count": 348,
        "gui_paired_run_count": 8,
        "full_success_count": 8,
        "learned_authorization_count": 4,
        "learned_control_event_count": 4,
        "unsafe_execution_count": 0,
        "analytical_mean_preentry_true_yz_error_mm": evaluation["analytical_mean_preentry_true_yz_error_mm"],
        "learned_mean_preentry_true_yz_error_mm": evaluation["learned_mean_preentry_true_yz_error_mm"],
        "maximum_paired_degradation_mm": evaluation["maximum_paired_degradation_mm"],
        "minimum_camera_platform_clearance_mm": evaluation["minimum_camera_platform_clearance_mm"],
        "minimum_visible_robot_platform_clearance_mm": evaluation["minimum_visible_robot_platform_clearance_mm"],
        "learned_output_controls_robot_when_explicitly_enabled": True,
        "learned_control_enabled_by_default": False,
        "world_x_rotation_or_contact_phase_learned_control": False,
        "new_motion_or_observation_added": False,
        "post_confirmation_tuning": False,
        "step_26_complete": True,
        "video_created": False,
        "next_action": "await_user_decision_on_next_substantive_step",
        "hashes": hashes(DOCS + CODE + EVIDENCE),
    }
    write(result_path, result)
    definition = {
        "step": "26",
        "status": "complete_26_5_gui_headless_consistency_passed",
        "definition_date": "2026-08-01",
        "completion_date": "2026-08-01",
        "title": "Traditional-safety-supervised limited learned pre-entry control",
        "substeps": {
            "26.1": "complete: authority protocol frozen; 55 checks passed",
            "26.2": "complete: zero-motion arbitration replay; 82 checks passed",
            "26.3": "complete: default-off runtime integration; 111 checks passed",
            "26.4": "complete: headless paired GPU 8/8, learned 4/4, unsafe zero; 262 checks passed",
            "26.5": "complete: renderer-feature remediation and new GUI paired confirmation 8/8, learned 4/4, unsafe zero; 348 checks passed",
        },
        "user_confirmation_received": True,
        "step_26_complete": True,
        "learned_control_enabled_by_default": False,
        "contact_phase_learning": False,
        "reinforcement_learning": False,
        "video_created": False,
        "next_substep": "await_user_decision_on_next_substantive_step",
        "hashes": hashes(DOCS + [
            "results/step_26_5_result_manifest.json",
            "results/step_26_4_paired_gpu_evaluation.json",
            "results/step_26_5_gui_confirmatory_evaluation.json",
        ]),
    }
    write(definition_path, definition)
    closeout = {
        "step": "26",
        "status": "complete",
        "date": "2026-08-01",
        "step_26_complete": True,
        "headless_confirmation_passed": True,
        "gui_confirmation_passed": True,
        "unsafe_execution_count": 0,
        "learned_control_enabled_by_default": False,
        "video_created": False,
        "hashes": hashes(DOCS + [
            "results/step_26_4_result_manifest.json",
            "results/step_26_5_result_manifest.json",
            "results/step_26_definition_manifest.json",
            "results/step_26_4_paired_gpu_evaluation.json",
            "results/step_26_5_gui_confirmatory_evaluation.json",
            "results/step_26_5_gui_confirmatory_summary.md",
        ]),
    }
    write(closeout_path, closeout)
    print("STEP_26_5_MANIFESTS: PASS (result, definition, closeout)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
