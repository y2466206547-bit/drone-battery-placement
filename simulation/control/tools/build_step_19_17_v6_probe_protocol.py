#!/usr/bin/env python3
"""Freeze the Step19.17-v6 three-condition viability probe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v6_probe_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def arguments(values: list[float]) -> list:
    by, bz, px, py, yaw, mass, friction, delay = values
    return [
        "--bay-body-translation-error-mm", 0.0, by, bz,
        "--new-battery-xy-mm", px, py,
        "--new-battery-yaw-deg", yaw,
        "--battery-mass", mass,
        "--friction-scale", friction,
        "--wrist-observation-delay-ms", delay,
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 probe protocol")
    conditions = [
        ("negative_y_tracking", 192210, [-0.69, 0.14, 0.70, -0.48, 0.15, 0.414, 1.01, 53.0]),
        ("positive_y_tracking", 192211, [0.55, 0.08, 0.74, -0.49, -0.07, 0.417, 0.96, 38.0]),
        ("heavy_low_friction_tracking", 192212, [0.64, -0.12, -0.65, 0.66, -0.23, 0.421, 0.79, 96.0]),
    ]
    cases = [
        {
            "case_id": f"step19_17_v6_probe_{condition_id}_candidate_analytic",
            "condition_id": condition_id,
            "condition_class": "candidate_viability_probe_not_full_matrix",
            "physical_system": "step19_17_v6_candidate_r2",
            "visual_method": "parent_preserving_r2",
            "arm": "analytic",
            "seed": seed,
            "fault": "none",
            "arguments": arguments(values),
        }
        for condition_id, seed, values in conditions
    ]
    inputs = [
        "pick_place_ik.py",
        "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_19_17_v6_bounded_force_bias_reliability.py",
        "tools/step_19_17_v6_bounded_force_bias_control.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "results/step_19_17_v6_ik_tolerance_cause.json",
        "results/step_19_17_v6_bounded_force_bias_audit.json",
        "results/step_19_17_v6_probe_definition.md",
        "results/step_19_17_v5_development_matrix.json",
        "results/step_30_9r2_confirmation_matrix.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    sources = [
        "tools/build_step_19_17_v6_probe_protocol.py",
        "tools/audit_step_19_17_v6_probe_protocol.py",
        "tools/run_step_19_17_v6_probe.py",
        "tools/analyze_step_19_17_v6_probe.py",
    ]
    payload = {
        "schema": "step_19_17_v6_probe_protocol_v1",
        "date": "2026-08-25",
        "status": "frozen_before_candidate_only_viability_probe",
        "scope": "three fresh analytic candidate probes; not the paired development matrix",
        "candidate": {
            "extract_ik_position_tolerance_mm": 0.01,
            "bias_step_min_max_mm": [0.02, 0.08],
            "maximum_absolute_bias_mm": 0.60,
            "axial_pause_during_unload": True,
            "contact_close_force_n": 50.0,
            "new_transport_force_n": 120.0,
            "hard_safety_threshold_change": False,
            "true_bay_or_clearance_control": False,
            "attachment": False,
        },
        "condition_generation": {
            "namespace": "192210-192212",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": [
                {"condition_id": condition_id, "seed": seed, "values": values}
                for condition_id, seed, values in conditions
            ],
        },
        "cases": cases,
        "planned_run_count": 3,
        "acceptance": {
            "candidate_success_valid_safe": "3_of_3",
            "candidate_unsafe": 0,
            "maximum_grasp_slip_mm": 2.0,
            "maximum_absolute_contact_gap_mm": 0.20,
            "guide_crossing": 0,
            "release_latch_timeout": 0,
            "controller_present": "3_of_3",
            "new_transport_margin_executed": "3_of_3",
        },
        "frozen_inputs": [record(relative) for relative in inputs],
        "frozen_sources": [record(relative) for relative in sources],
        "execution": {
            "headless": True,
            "max_steps": 40000,
            "timeout_s": 360,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent": True,
        },
        "outputs": {
            "marker": "results/step_19_17_v6_probe_execution_marker.json",
            "raw": "results/step_19_17_v6_probe_raw",
            "matrix": "results/step_19_17_v6_probe_matrix.json",
            "analysis": "results/step_19_17_v6_probe_analysis.json",
        },
        "next_stop": "full paired matrix allowed only if all probe gates pass",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_19_17_V6_PROBE_PROTOCOL: FROZEN (3 candidate analytic probes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
