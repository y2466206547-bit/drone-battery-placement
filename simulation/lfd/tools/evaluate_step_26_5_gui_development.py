#!/usr/bin/env python3
"""Independently accept and seal Step-26.5 before GUI confirmation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_5_gui_consistency_protocol import CONFIRMATORY_CONDITIONS
from steps.experiments.step_26_5c_geometry_model_freeze import MODEL_SHA256
from tools.run_step_26_5_gui_paired_confirmation import command_for

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_5_geometry_feature_protocol.json"
MODEL = RESULTS / "step_26_5_geometry_behavior_cloning_model.json"
TRAINING = RESULTS / "step_26_5_geometry_training_evaluation.json"
PRECONFIRMATION = RESULTS / "step_26_5_geometry_preconfirmation_evaluation.json"
DEVELOPMENT_MANIFEST = RESULTS / "step_26_5_gui_integration_development_manifest.json"
CONTROLLER = ROOT / "pick_place_ik.py"
ADAPTER = ROOT / "tools/step_26_3_runtime_limited_control.py"
RUNNER = ROOT / "tools/run_step_26_5_gui_paired_confirmation.py"
EVALUATION = RESULTS / "step_26_5_gui_development_evaluation.json"
SEAL = RESULTS / "step_26_5_gui_confirmatory_seal.json"
STEP_26_4_MANIFEST = RESULTS / "step_26_4_paired_gpu_run_manifest.json"
STEP_26_4_EVALUATION = RESULTS / "step_26_4_paired_gpu_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    if EVALUATION.exists() or SEAL.exists():
        raise FileExistsError("Refusing to overwrite Step-26.5 development acceptance")
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    protocol = load_json(PROTOCOL)
    training = load_json(TRAINING)
    preconfirmation = load_json(PRECONFIRMATION)
    manifest = load_json(DEVELOPMENT_MANIFEST)
    require(sha256(MODEL) == MODEL_SHA256, "model_freeze")
    require(training["result"] == "PASS", "training_pass")
    require(preconfirmation["result"] == "PASS", "preconfirmation_pass")
    require(preconfirmation["new_gui_confirmation_opened"] is False, "confirmation_unopened_offline")
    require(manifest["mode"] == "development" and manifest["complete"], "development_manifest_complete")
    require(manifest["planned_run_count"] == 1 and len(manifest["runs"]) == 1, "one_development_run")
    require(manifest["headless"] is False and manifest["normal_speed_step_delay_s"] == 0.0, "normal_speed_gui")
    run = manifest["runs"][0]
    require(run["return_code"] == 0 and not run["timed_out"], "clean_process_exit")
    require(run["result"] == "SUCCESS" and run["runtime_present"], "complete_swap_success")
    require(not run["unsafe_text_detected"], "unsafe_text_absent")
    require(run["arm"] == "limited_learned", "learned_arm")
    arbitration = run["arbitration"]
    require(arbitration["decision"] == "grant_limited_learned_authority", "authority_granted")
    require(arbitration["learned_authority_granted"] is True, "authority_boolean")
    require(arbitration["learned_control_event_count"] == 1, "exactly_one_event")
    require(arbitration["learned_output_controls_robot"] is True, "learned_yz_controls_reference")
    require(arbitration["world_x_control_mm"] == 0.0, "world_x_zero")
    require(arbitration["rotation_control"] is False, "rotation_zero")
    require(arbitration["contact_phase_control"] is False, "contact_control_zero")
    require(arbitration["disabled_before_force_insert"] is True, "disabled_before_contact")
    require(arbitration["maximum_learned_frame_residual_mm"] <= 0.20, "frame_residual_limit")
    require(arbitration["learned_expert_disagreement_mm"] <= 0.30, "expert_disagreement_limit")
    metrics = run["metrics"]
    require(metrics["new_battery_seated"] == 1, "new_battery_seated")
    require(metrics["new_lateral_error_mm"] <= 1.0 and abs(metrics["new_axial_error_mm"]) <= 1.0, "seat_tolerance")
    require(metrics["visual_preentry_true_yz_error_mm"] <= 0.40, "preentry_true_error")
    require(metrics["max_lateral_force_n"] == 0.0, "insertion_lateral_force_zero")
    require(metrics["max_gripper_bay_force_n"] == 0.0, "gripper_bay_force_zero")
    require(metrics["max_battery_carrier_force_n"] == 0.0, "battery_carrier_force_zero")
    require(metrics["max_gripper_carrier_force_n"] == 0.0, "gripper_carrier_force_zero")
    require(metrics["max_robot_carrier_force_n"] == 0.0, "robot_carrier_force_zero")
    require(metrics["min_new_clearance_mm"] > 0.0, "new_insertion_positive_clearance")
    log_path = ROOT / run["output_directory"] / "run.log"
    log = log_path.read_text(encoding="utf-8")
    camera_match = re.search(r"Camera/platform swept clearance: min=([-0-9.]+) mm, required=([-0-9.]+)", log)
    visible_match = re.search(r"Visible robot/gripper platform clearance across the complete task: min=([-0-9.]+) mm, required=([-0-9.]+)", log)
    require(camera_match is not None and float(camera_match.group(1)) >= float(camera_match.group(2)), "camera_platform_clearance")
    require(visible_match is not None and float(visible_match.group(1)) >= float(visible_match.group(2)), "visible_robot_platform_clearance")
    require("RESULT: SUCCESS" in log, "result_log_success")
    require(not re.search(r"Unsafe .*contact|geometrically crossed|penetrat(?:e|ion)", log, re.IGNORECASE), "no_penetration_or_unsafe_contact")
    require(manifest["controller_sha256"] == sha256(CONTROLLER), "controller_hash")
    require(manifest["runtime_adapter_sha256"] == sha256(ADAPTER), "adapter_hash")
    require(manifest["model_sha256"] == sha256(MODEL), "manifest_model_hash")
    require(manifest["protocol_sha256"] == sha256(PROTOCOL), "manifest_protocol_hash")
    expected_command = command_for(
        {
            "condition_id": run["condition_id"],
            "seed": run["seed"],
            "bay_body_translation_error_mm": run["bay_body_translation_error_mm"],
        },
        run["arm"],
        ROOT / run["output_directory"],
        40000,
    )
    require(run["command"] == expected_command, "development_command_reconstruction")
    require(sha256(STEP_26_4_MANIFEST) == "4917b96dd70d786df59d4b0125f792715128c82e7a3394451ffd718a3246d3af", "step_26_4_manifest_immutable")
    require(sha256(STEP_26_4_EVALUATION) == "41373babaea4a7a62def95ffec5dc5ff05421a68639799027fa8006bddbb4347", "step_26_4_evaluation_immutable")
    require(not (RESULTS / "step_26_5_gui_confirmatory_run_manifest.json").exists(), "confirmation_manifest_absent")
    require(not (RESULTS / "step_26_5_gui_confirmatory_raw").exists(), "confirmation_raw_absent")
    require(protocol["unchanged_confirmation_conditions"] == [dict(row) for row in CONFIRMATORY_CONDITIONS], "confirmation_matrix_unchanged")

    evaluation = {
        "schema": "step_26_5_gui_development_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "development_run_count": 1,
        "safe_complete_swap_count": 1,
        "learned_authorization_count": 1,
        "learned_control_event_count": 1,
        "candidate_yz_mm": arbitration["candidate_learned_correction_yz_mm"],
        "analytical_yz_mm": arbitration["analytical_correction_yz_mm"],
        "learned_expert_disagreement_mm": arbitration["learned_expert_disagreement_mm"],
        "maximum_learned_frame_residual_mm": arbitration["maximum_learned_frame_residual_mm"],
        "preentry_true_yz_error_mm": metrics["visual_preentry_true_yz_error_mm"],
        "camera_platform_clearance_mm": float(camera_match.group(1)),
        "visible_robot_platform_clearance_mm": float(visible_match.group(1)),
        "unsafe_execution_count": 0,
        "new_gui_confirmation_opened": False,
        "video_created": False,
    }
    EVALUATION.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    seal: dict[str, Any] = {
        "schema": "step_26_5_gui_confirmatory_seal_v1",
        "date_sealed_before_confirmation": "2026-08-01",
        "status": "sealed_before_new_gui_confirmation",
        "confirmation_conditions": [dict(row) for row in CONFIRMATORY_CONDITIONS],
        "planned_run_count": 8,
        "hashes": {
            "protocol": sha256(PROTOCOL),
            "model": sha256(MODEL),
            "controller": sha256(CONTROLLER),
            "runtime_adapter": sha256(ADAPTER),
            "runner": sha256(RUNNER),
            "training_evaluation": sha256(TRAINING),
            "preconfirmation_evaluation": sha256(PRECONFIRMATION),
            "gui_development_manifest": sha256(DEVELOPMENT_MANIFEST),
            "gui_development_evaluation": sha256(EVALUATION),
        },
        "new_confirmation_opened": False,
        "post_seal_training_selection_calibration_threshold_or_control_change_allowed": False,
        "video_created": False,
    }
    SEAL.write_text(json.dumps(seal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_26_5_GUI_DEVELOPMENT: PASS "
        f"({len(checks)} checks, 1/1 safe authorized normal-speed GUI run; confirmation sealed and unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
