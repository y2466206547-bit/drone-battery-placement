#!/usr/bin/env python3
"""Freeze the fresh Step19.17-v4 development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]; OUTPUT = ROOT / "results/step_19_17_v4_development_protocol.json"
def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def record(relative: str) -> dict:
    path = ROOT / relative; return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}
def arguments(v: list[float]) -> list:
    by, bz, px, py, yaw, mass, friction, delay = v; return ["--bay-body-translation-error-mm", 0.0, by, bz, "--new-battery-xy-mm", px, py, "--new-battery-yaw-deg", yaw, "--battery-mass", mass, "--friction-scale", friction, "--wrist-observation-delay-ms", delay]


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step19.17-v4 protocol")
    conditions = [
        ("negative_y_sideforce", 192000, [-0.66, 0.12, 0.70, -0.45, 0.15, 0.412, 1.04, 49.0]),
        ("positive_y_sideforce", 192001, [0.51, 0.11, 0.71, -0.48, -0.08, 0.415, 0.97, 34.0]),
        ("heavy_low_friction_transport", 192002, [0.60, -0.11, -0.65, 0.62, -0.21, 0.419, 0.81, 92.0]),
    ]
    cases = []
    for cid, seed, values in conditions:
        args = arguments(values); cases.append({"case_id": f"step19_17_v4_{cid}_current_analytic", "condition_id": cid, "condition_class": "supported", "physical_system": "step19_16_current_r2", "visual_method": "parent_preserving_r2", "arm": "analytic", "seed": seed, "fault": "none", "arguments": args})
        for arm in ("analytic", "learned"): cases.append({"case_id": f"step19_17_v4_{cid}_candidate_{arm}", "condition_id": cid, "condition_class": "supported", "physical_system": "step19_17_v4_candidate_r2", "visual_method": "parent_preserving_r2", "arm": arm, "seed": seed, "fault": "none", "arguments": args})
    inputs = ["pick_place_ik.py", "steps/step_19_16_visible_physical_friction_grasp.py", "steps/step_30_9r2_parent_preserving_reliability.py", "steps/step_19_17_v4_signed_side_force_reliability.py", "tools/step_19_17_v4_directional_force_control.py", "tools/step_30_9r2_parent_preserving_fallback.py", "results/step_19_17_v4_directional_control_audit.json", "results/step_19_17_development_matrix.json", "results/step_19_17_v2_development_matrix.json", "results/step_19_17_v3_development_matrix.json", "results/step_30_9r2_confirmation_matrix.json", "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt", "results/step_28_8_quality_residual_model.json"]
    sources = ["tools/build_step_19_17_v4_development_protocol.py", "tools/audit_step_19_17_v4_development_protocol.py", "tools/run_step_19_17_v4_development_matrix.py", "tools/analyze_step_19_17_v4_development.py"]
    payload = {"schema": "step_19_17_v4_development_protocol_v1", "date": "2026-08-25", "status": "frozen_before_fresh_v4_development", "scope": "Step19 signed y-minus/y-plus contact-force unloading only; R2/RL/LfD unchanged", "candidate": {"contact_close_force_n": 50.0, "new_transport_force_n": 120.0, "clearance_guard_release_mm": [0.30, 0.40], "precenter_max_step_mm": 0.10, "support_unload_step_mm": 0.08, "load_transfer_overlap_mm": 40.0, "side_activation_force_n": 2.0, "side_imbalance_deadband_n": 0.50, "directional_reference_offset_mm": 0.50, "new_true_bay_or_clearance_control": False, "hard_safety_threshold_change": False, "attachment": False}, "condition_generation": {"namespace": "192000-192002", "prior_seed_overlap_count": 0, "conditions_selected_before_execution": True, "conditions": [{"condition_id": c, "seed": s, "values": v} for c, s, v in conditions]}, "cases": cases, "planned_run_count": 9, "frozen_inputs": [record(x) for x in inputs], "frozen_sources": [record(x) for x in sources], "execution": {"headless": True, "max_steps": 40000, "timeout_s": 360, "completed_case_rerun_forbidden": True, "resume_only_absent": True}, "acceptance": {"candidate_complete_success": "6_of_6", "candidate_unsafe": 0, "maximum_grasp_slip_mm": 2.0, "maximum_absolute_contact_gap_mm": 0.20, "guide_crossing": 0, "release_latch_timeout": 0, "new_transport_margin_executed": "6_of_6", "directional_controller_present": "6_of_6", "both_directional_unload_signs_observed": True, "baseline_outcomes_retained_without_success_requirement": True}, "negative_result_policy": "retain every row; no parameter, condition, threshold, denominator, learning, visual, or force-direction change after opening", "outputs": {"marker": "results/step_19_17_v4_development_execution_marker.json", "raw": "results/step_19_17_v4_development_raw", "matrix": "results/step_19_17_v4_development_matrix.json", "analysis": "results/step_19_17_v4_development_analysis.json"}, "video_created": False, "next_stop": "after analysis/documentation; GUI only if accepted"}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n"); print("STEP_19_17_V4_PROTOCOL: FROZEN (3 current + 6 candidate)"); return 0


if __name__ == "__main__": raise SystemExit(main())
