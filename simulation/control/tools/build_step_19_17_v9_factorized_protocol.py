#!/usr/bin/env python3
"""Freeze the Step19.17-v9 four-arm factorized short diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v9_factorized_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def arguments(values: list[float]) -> list[object]:
    body_y, body_z, pack_x, pack_y, yaw, mass, friction, delay = values
    return [
        "--bay-body-translation-error-mm", 0.0, body_y, body_z,
        "--new-battery-xy-mm", pack_x, pack_y,
        "--new-battery-yaw-deg", yaw,
        "--battery-mass", mass,
        "--friction-scale", friction,
        "--wrist-observation-delay-ms", delay,
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 factorized protocol")
    conditions = [
        ("negative_y_factor", 192240, [-0.62, 0.11, 0.67, -0.45, 0.13, 0.413, 1.01, 50.0]),
        ("positive_y_factor", 192241, [0.50, 0.06, 0.71, -0.48, -0.06, 0.417, 0.97, 42.0]),
        ("heavy_low_friction_factor", 192242, [0.60, -0.10, -0.62, 0.63, -0.21, 0.420, 0.80, 95.0]),
    ]
    arms = [
        ("original", -3.0, -0.45, "steps/step_19_17_v9_original_bias_diagnostic.py"),
        ("y_neutral", 0.0, -0.45, "steps/step_19_17_v9_y_neutral_diagnostic.py"),
        ("roll_neutral", -3.0, 0.0, "steps/step_19_17_v9_roll_neutral_diagnostic.py"),
        ("both_neutral", 0.0, 0.0, "steps/step_19_17_v9_both_neutral_diagnostic.py"),
    ]
    cases = []
    for condition_id, seed, values in conditions:
        for arm, y_bias, roll_bias, controller in arms:
            cases.append({
                "case_id": f"step19_17_v9_{condition_id}_{arm}",
                "condition_id": condition_id,
                "condition_class": "factorized_close_extract_diagnostic_not_full_task",
                "factor_arm": arm,
                "mechanical_y_bias_mm": y_bias,
                "mechanical_roll_bias_deg": roll_bias,
                "controller": controller,
                "visual_method": "parent_preserving_r2",
                "arm": "analytic",
                "seed": seed,
                "fault": "none",
                "arguments": arguments(values),
            })
    inputs = [
        "pick_place_ik.py",
        "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py",
        "tools/step_19_17_v7_entry_anchor_control.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "tools/run_step_30_9r2_development_matrix.py",
        "tools/run_step_30_7_development_matrix.py",
        "tools/run_step_27_3_robustness_matrix.py",
        "tools/step_19_17_v9_factorized_diagnostic.py",
        *[row[3] for row in arms],
        "results/step_19_17_v9_factorized_definition.md",
        "results/step_19_17_v9_factorized_isolation_audit.json",
        "results/step_19_17_v9_factorized_isolation_audit_v2.json",
        "results/step_19_17_v9_factorized_isolation_audit_v3.json",
        "results/step_19_17_v8_result_manifest.json",
        "results/step_19_17_v8_result_manifest_audit.json",
        "results/step_19_17_v8_bias_pair_matrix.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    sources = [
        "tools/build_step_19_17_v9_factorized_protocol.py",
        "tools/audit_step_19_17_v9_factorized_protocol.py",
        "tools/run_step_19_17_v9_factorized.py",
        "tools/analyze_step_19_17_v9_factorized.py",
    ]
    payload = {
        "schema": "step_19_17_v9_factorized_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_four_arm_short_diagnostic",
        "scope": "three fresh matched conditions by four Y/roll bias arms; physical close plus first 50 mm extraction only",
        "factor_design": {
            "arms": [
                {"factor_arm": arm, "mechanical_y_bias_mm": y_bias, "mechanical_roll_bias_deg": roll_bias, "controller": controller}
                for arm, y_bias, roll_bias, controller in arms
            ],
            "diagnostic_travel_mm": 50.0,
            "full_task_success_claim": False,
            "single_factor_main_effects_identifiable": True,
        },
        "condition_generation": {
            "namespace": "192240-192242",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": [
                {"condition_id": condition_id, "seed": seed, "values": values}
                for condition_id, seed, values in conditions
            ],
        },
        "cases": cases,
        "planned_run_count": 12,
        "interpretability_gates": {
            "completed_valid_rows": "12_of_12",
            "exact_four_arm_pairs": "3_of_3",
            "runtime_bias_identity": "12_of_12",
            "original_reaches_50mm": "at_least_2_of_3",
            "full_neutral_is_diagnostic_only": True,
        },
        "single_arm_advancement_gate": {
            "eligible_arms": ["y_neutral", "roll_neutral"],
            "diagnostic_complete_safe": "3_of_3",
            "guide_crossing": 0,
            "sustained_wall_or_support_failure": 0,
            "maximum_paired_wall_force_regression_n": 0.50,
            "maximum_grasp_slip_mm": 2.0,
            "hard_safety_threshold_change": False,
        },
        "frozen_inputs": [record(relative) for relative in inputs],
        "frozen_sources": [record(relative) for relative in sources],
        "execution": {
            "headless": True,
            "max_steps": 15000,
            "timeout_s": 240,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent": True,
        },
        "outputs": {
            "marker": "results/step_19_17_v9_factorized_execution_marker.json",
            "raw": "results/step_19_17_v9_factorized_raw",
            "matrix": "results/step_19_17_v9_factorized_matrix.json",
            "analysis": "results/step_19_17_v9_factorized_analysis.json",
        },
        "next_stop": "full-task candidate allowed only for a single-neutral arm passing every preregistered advancement gate",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_19_17_V9_FACTORIZED_PROTOCOL: FROZEN (12 short diagnostic runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
