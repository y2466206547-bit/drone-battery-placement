#!/usr/bin/env python3
"""Freeze the Step19.17 fresh physical-reliability development matrix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_development_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rec(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def arguments(v: list[float]) -> list:
    by, bz, px, py, yaw, mass, friction, delay = v
    return ["--bay-body-translation-error-mm", 0.0, by, bz, "--new-battery-xy-mm", px, py, "--new-battery-yaw-deg", yaw, "--battery-mass", mass, "--friction-scale", friction, "--wrist-observation-delay-ms", delay]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17 development protocol")
    conditions = [
        ("heavy_low_friction_transport_margin", 191700, [0.58, -0.11, -0.64, 0.54, -0.16, 0.411, 0.85, 83.0]),
        ("negative_y_guided_extraction_margin", 191701, [-0.59, 0.10, 0.68, -0.36, 0.15, 0.408, 1.05, 41.0]),
        ("positive_heavy_support_unload", 191702, [0.44, 0.09, 0.70, -0.49, -0.06, 0.412, 0.94, 32.0]),
    ]
    cases = []
    for cid, seed, values in conditions:
        args = arguments(values)
        cases.append({"case_id": f"step19_17_{cid}_current_analytic", "condition_id": cid, "condition_class": "supported", "physical_system": "step19_16_current_r2", "visual_method": "parent_preserving_r2", "arm": "analytic", "seed": seed, "fault": "none", "arguments": args})
        for arm in ("analytic", "learned"):
            cases.append({"case_id": f"step19_17_{cid}_candidate_{arm}", "condition_id": cid, "condition_class": "supported", "physical_system": "step19_17_candidate_r2", "visual_method": "parent_preserving_r2", "arm": arm, "seed": seed, "fault": "none", "arguments": args})
    inputs = [
        "pick_place_ik.py", "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_30_9r2_parent_preserving_reliability.py",
        "steps/step_19_17_old_battery_physical_reliability.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "results/step_19_17_readonly_failure_boundary.json",
        "results/step_30_9r2_confirmation_matrix.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    sources = [
        "tools/build_step_19_17_development_protocol.py",
        "tools/audit_step_19_17_development_protocol.py",
        "tools/run_step_19_17_development_matrix.py",
        "tools/analyze_step_19_17_development.py",
    ]
    payload = {
        "schema": "step_19_17_development_protocol_v1", "date": "2026-08-25",
        "status": "frozen_before_fresh_physical_development",
        "scope": "physical old/new battery grasp-latch-extraction margin only; R2/RL/LfD unchanged",
        "condition_generation": {"namespace": "191700-191702", "prior_seed_overlap_count": 0, "conditions_selected_before_execution": True, "conditions": [{"condition_id": c, "seed": s, "values": v} for c, s, v in conditions]},
        "cases": cases, "planned_run_count": 9,
        "frozen_inputs": [rec(x) for x in inputs], "frozen_sources": [rec(x) for x in sources],
        "execution": {"headless": True, "max_steps": 40000, "timeout_s": 360, "completed_case_rerun_forbidden": True, "resume_only_absent": True},
        "acceptance": {"candidate_complete_success": "6_of_6", "candidate_unsafe": 0, "maximum_grasp_slip_mm": 2.0, "maximum_absolute_contact_gap_mm": 0.20, "guide_crossing": 0, "release_latch_timeout": 0, "baseline_outcomes_retained_without_success_requirement": True},
        "negative_result_policy": "retain every row; no parameter, condition, threshold, denominator, learning, or visual change after opening",
        "outputs": {"marker": "results/step_19_17_development_execution_marker.json", "raw": "results/step_19_17_development_raw", "matrix": "results/step_19_17_development_matrix.json", "analysis": "results/step_19_17_development_analysis.json"},
        "video_created": False, "next_stop": "after development analysis and documentation, before GUI or independent confirmation",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_19_17_DEVELOPMENT_PROTOCOL: FROZEN (3 current + 6 candidate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
