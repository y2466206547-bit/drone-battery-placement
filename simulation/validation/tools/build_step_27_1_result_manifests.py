#!/usr/bin/env python3
"""Build the three synchronized Step-27 manifests after 27.3 closeout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCUMENTS = (
    "README.md",
    "PROJECT_STATUS.md",
    "PAPER_LOGIC.md",
    "RESEARCH_ROADMAP.md",
    "steps/README.md",
)
DEFINITION_MANIFEST = RESULTS / "step_27_definition_manifest.json"
RESULT_MANIFEST = RESULTS / "step_27_1_result_manifest.json"
CLOSEOUT_MANIFEST = RESULTS / "step_27_closeout_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "sha256": sha256(path)}


def tree_record(relative: str) -> dict[str, Any]:
    root = ROOT / relative
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        name = path.relative_to(root).as_posix()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "path": relative,
        "sha256": digest.hexdigest(),
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
    }


def write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    validation_path = RESULTS / "step_27_1_zero_penetration_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("accepted") or len(validation.get("runs", [])) != 3:
        raise AssertionError("Step-27.1 formal validation is not accepted")
    gui_validation_path = RESULTS / "step_27_2_gui_visual_review_validation.json"
    gui_validation = json.loads(gui_validation_path.read_text(encoding="utf-8"))
    if not gui_validation.get("accepted"):
        raise AssertionError("Step-27.2 GUI visual review is not accepted")
    robustness_path = RESULTS / "step_27_3_robustness_validation.json"
    robustness = json.loads(robustness_path.read_text(encoding="utf-8"))
    robustness_runs = robustness.get("runs", [])
    success_runs = [row for row in robustness_runs if row.get("result") == "SUCCESS"]
    rejected_runs = [row for row in robustness_runs if row.get("result") != "SUCCESS"]
    if (
        not robustness.get("complete")
        or not robustness.get("accepted")
        or len(robustness_runs) != 15
        or len(success_runs) != 9
        or len(rejected_runs) != 6
        or not all(row.get("accepted") for row in robustness_runs)
        or not robustness.get("repeatability", {}).get("accepted")
    ):
        raise AssertionError("Step-27.3 robustness validation is not accepted")
    video_validation_path = RESULTS / "step_27_final_video_validation.json"
    video_validation = json.loads(video_validation_path.read_text(encoding="utf-8"))
    video = video_validation.get("video", {})
    video_relative = str(video.get("path", ""))
    video_path = ROOT / video_relative
    if (
        not video_validation.get("accepted")
        or video_validation.get("runtime_result", {}).get("result") != "SUCCESS"
        or not video_validation.get("recording_contract", {}).get("single_continuous_take")
        or not video_validation.get("recording_contract", {}).get("normal_simulation_speed")
        or video_validation.get("recording_contract", {}).get("postproduction_speed_change")
        or not video.get("full_decode_passed")
        or not video_path.is_file()
        or video.get("sha256") != sha256(video_path)
    ):
        raise AssertionError("Step-27 final video validation is not accepted")

    definition = {
        "schema": "step_27_definition_manifest_v4",
        "date": "2026-08-10",
        "status": "complete",
        "user_authorized_step_27": True,
        "step_27_complete": True,
        "substeps": {
            "27.1": "accepted_three_condition_headless_zero_penetration_validation",
            "27.2": "accepted_normal_speed_gui_full_process_visual_review",
            "27.3": "accepted_combination_robustness_and_precontact_rejection_matrix",
        },
        "next_substep": None,
        "video_created": True,
        "video_path": video_relative,
        "hashes": {
            "definition": record("results/step_27_definition.md"),
            "controller": record(
                "steps/experiments/step_27_3_combination_robustness_closed_loop.py"
            ),
            "step_27_1_source_lock": record(
                "steps/experiments/step_27_1_zero_penetration_closed_loop.py"
            ),
            "step_27_2_source_lock": record(
                "steps/experiments/step_27_2_gui_visual_review_closed_loop.py"
            ),
            "step_27_3_source_lock": record(
                "steps/experiments/step_27_3_combination_robustness_closed_loop.py"
            ),
            "step_27_3_protocol_builder": record(
                "tools/build_step_27_3_robustness_protocol.py"
            ),
            "step_27_3_runner": record(
                "tools/run_step_27_3_robustness_matrix.py"
            ),
            "old_multiview_inference": record(
                "tools/step_23_7_wrist_old_battery_multiview_shadow.py"
            ),
            "step_23_closeout": record("results/step_23_closeout_manifest.json"),
            "step_26_closeout": record("results/step_26_closeout_manifest.json"),
            "final_video_summary": record("results/step_27_final_video_summary.md"),
            "final_video_validation": record(
                "results/step_27_final_video_validation.json"
            ),
            "final_video": record(video_relative),
        },
    }
    write(DEFINITION_MANIFEST, definition)

    result = {
        "schema": "step_27_1_result_manifest_v1",
        "date": "2026-08-02",
        "status": "accepted_headless_formal_validation",
        "accepted": True,
        "case_count": 3,
        "all_complete_task_success": True,
        "all_old_clearances_strictly_positive": True,
        "all_load_transfers_executed": True,
        "all_noninterface_contact_zero": True,
        "minimum_old_clearance_mm": min(
            float(row["metrics"]["min_old_clearance_mm"])
            for row in validation["runs"]
        ),
        "video_created": False,
        "video_scope": "historical_27_1_result_only",
        "documentation_sync": {
            relative: record(relative) for relative in DOCUMENTS
        },
        "evidence": {
            "definition_manifest": record(
                "results/step_27_definition_manifest.json"
            ),
            "controller_at_validation": record(
                "steps/experiments/step_27_1_zero_penetration_closed_loop.py"
            ),
            "source_lock": record(
                "steps/experiments/step_27_1_zero_penetration_closed_loop.py"
            ),
            "old_multiview_inference_sha256_recorded_at_validation":
                validation["old_multiview_inference_sha256"],
            "runner": record(
                "tools/run_step_27_1_zero_penetration_validation.py"
            ),
            "manifest_builder": record(
                "tools/build_step_27_1_result_manifests.py"
            ),
            "sync_audit": record("tools/audit_current_project_sync.py"),
            "definition": record("results/step_27_definition.md"),
            "summary": record(
                "results/step_27_1_zero_penetration_closed_loop_summary.md"
            ),
            "validation": record(
                "results/step_27_1_zero_penetration_validation.json"
            ),
            "formal_raw_tree": tree_record(
                "results/step_27_1_zero_penetration_formal_raw"
            ),
        },
    }
    write(RESULT_MANIFEST, result)

    closeout = {
        "schema": "step_27_closeout_manifest_v4",
        "date": "2026-08-10",
        "status": "complete",
        "step_27_1_headless_complete": True,
        "step_27_2_gui_complete": True,
        "step_27_3_robustness_complete": True,
        "step_27_complete": True,
        "gui_visual_review_complete": True,
        "gui_review_speed": "normal",
        "user_visual_acceptance": True,
        "user_visual_acceptance_source": "step_27_2_normal_speed_gui_review",
        "step_27_3_final_gui_machine_display_recheck_complete": True,
        "step_27_3_final_gui_recheck_is_new_user_acceptance": False,
        "no_visible_penetration_observed": True,
        "known_nonblocking_limitation": "slight TAA softness on the inner gripper edge during empty-bay observation",
        "next_substep": None,
        "video_created": True,
        "video_path": video_relative,
        "step_27_final_video_machine_recording_complete": True,
        "step_27_final_video_user_reviewed": True,
        "step_27_final_video_user_accepted": True,
        "step_27_final_video_duration_s": float(video["duration_s"]),
        "step_27_final_video_frame_count": int(video["frame_count"]),
        "step_27_3_formal_case_count": len(robustness_runs),
        "step_27_3_complete_swap_count": len(success_runs),
        "step_27_3_precontact_safe_rejection_count": len(rejected_runs),
        "step_27_3_all_forbidden_contacts_zero": True,
        "step_27_3_repeatability_accepted": True,
        "hashes": {
            "definition_manifest": record(
                "results/step_27_definition_manifest.json"
            ),
            "result_manifest": record("results/step_27_1_result_manifest.json"),
            "maintenance_history": record(
                "results/project_maintenance_history.md"
            ),
            "controller": record(
                "steps/experiments/step_27_3_combination_robustness_closed_loop.py"
            ),
            "source_lock": record(
                "steps/experiments/step_27_3_combination_robustness_closed_loop.py"
            ),
            "step_27_2_source_lock": record(
                "steps/experiments/step_27_2_gui_visual_review_closed_loop.py"
            ),
            "old_multiview_inference": record(
                "tools/step_23_7_wrist_old_battery_multiview_shadow.py"
            ),
            "gui_summary": record(
                "results/step_27_2_gui_visual_review_summary.md"
            ),
            "gui_validation": record(
                "results/step_27_2_gui_visual_review_validation.json"
            ),
            "headless_safety_tree": tree_record(
                "results/step_27_2_gui_visual_review/headless_full_safety_audit"
            ),
            "headless_inference_tree": tree_record(
                "results/step_27_2_gui_visual_review/headless_full_safety_audit_old_inference"
            ),
            "accepted_gui_tree": tree_record(
                "results/step_27_2_gui_visual_review/gui_normal_speed_accepted"
            ),
            "accepted_gui_inference_tree": tree_record(
                "results/step_27_2_gui_visual_review/gui_normal_speed_accepted_old_inference"
            ),
            "robustness_summary": record(
                "results/step_27_3_combination_robustness_summary.md"
            ),
            "robustness_protocol": record(
                "results/step_27_3_robustness_protocol.json"
            ),
            "robustness_validation": record(
                "results/step_27_3_robustness_validation.json"
            ),
            "robustness_formal_raw_tree": tree_record(
                "results/step_27_3_robustness_formal_raw"
            ),
            "final_gui_machine_display_recheck_tree": tree_record(
                "results/step_27_3_gui_visual_review"
            ),
            "final_gui_machine_display_recheck_inference_tree": tree_record(
                "results/step_27_3_gui_visual_review_old_inference"
            ),
            "final_video_summary": record(
                "results/step_27_final_video_summary.md"
            ),
            "final_video_validation": record(
                "results/step_27_final_video_validation.json"
            ),
            "final_video": record(video_relative),
            "final_video_camera_audit_tree": tree_record(
                "results/step_27_video_run"
            ),
            "final_video_old_inference_tree": tree_record(
                "results/step_27_video_run_old_inference"
            ),
            "video_recording_failed_attempt_tree": tree_record(
                "results/development_archive/step_27_video_recording_attempt_01_precontact_rejection"
            ),
            "robustness_development_history": record(
                "results/development_archive/step_27_3_development_history.md"
            ),
            "robustness_protocol_builder": record(
                "tools/build_step_27_3_robustness_protocol.py"
            ),
            "robustness_runner": record(
                "tools/run_step_27_3_robustness_matrix.py"
            ),
            "manifest_builder": record(
                "tools/build_step_27_1_result_manifests.py"
            ),
            "sync_audit": record("tools/audit_current_project_sync.py"),
        },
    }
    write(CLOSEOUT_MANIFEST, closeout)
    print(
        "STEP_27_MANIFEST_BUILD: PASS "
        "(definition, 27.1 historical result, 27.2 GUI, 27.3 closeout)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
