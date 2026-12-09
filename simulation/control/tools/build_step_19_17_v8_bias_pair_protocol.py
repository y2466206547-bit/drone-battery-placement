#!/usr/bin/env python3
"""Freeze the Step19.17-v8 original/neutral mechanical-bias causal pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"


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
        raise FileExistsError("Refusing to overwrite v8 bias-pair protocol")
    conditions = [
        ("negative_y_bias_pair", 192230, [-0.68, 0.13, 0.69, -0.47, 0.15, 0.415, 1.00, 52.0]),
        ("positive_y_bias_pair", 192231, [0.54, 0.08, 0.73, -0.49, -0.07, 0.418, 0.96, 40.0]),
        ("heavy_low_friction_bias_pair", 192232, [0.63, -0.12, -0.64, 0.65, -0.23, 0.421, 0.79, 97.0]),
    ]
    cases = []
    for condition_id, seed, values in conditions:
        for bias_arm, physical_system in (
            ("original_bias", "step19_17_v7_original_bias_r2"),
            ("neutral_bias", "step19_17_v8_neutral_bias_r2"),
        ):
            cases.append({
                "case_id": f"step19_17_v8_pair_{condition_id}_{bias_arm}_analytic",
                "condition_id": condition_id,
                "condition_class": "paired_causal_diagnostic_not_full_matrix",
                "bias_arm": bias_arm,
                "physical_system": physical_system,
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
        "steps/step_19_17_v8_neutral_grasp_bias_reliability.py",
        "tools/step_19_17_v7_entry_anchor_control.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "results/step_19_17_v8_neutral_bias_isolation_audit.json",
        "results/step_19_17_v8_bias_pair_definition.md",
        "results/step_19_17_v7_probe_matrix.json",
        "results/step_19_17_v7_probe_analysis.json",
        "results/step_30_9r2_confirmation_matrix.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    sources = [
        "tools/build_step_19_17_v8_bias_pair_protocol.py",
        "tools/audit_step_19_17_v8_bias_pair_protocol.py",
        "tools/run_step_19_17_v8_bias_pair.py",
        "tools/analyze_step_19_17_v8_bias_pair.py",
    ]
    payload = {
        "schema": "step_19_17_v8_bias_pair_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_paired_causal_execution",
        "scope": "three fresh matched conditions, original v7 bias versus neutral v8 bias; diagnostic only",
        "causal_contrast": {
            "original": {"mechanical_y_bias_mm": -3.0, "mechanical_roll_bias_deg": -0.45},
            "neutral": {"mechanical_y_bias_mm": 0.0, "mechanical_roll_bias_deg": 0.0},
            "joint_change_limitation": "Y and roll are neutralized together; individual effects are not identifiable",
            "all_other_v7_runtime_changes": [],
        },
        "condition_generation": {
            "namespace": "192230-192232",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": [
                {"condition_id": condition_id, "seed": seed, "values": values}
                for condition_id, seed, values in conditions
            ],
        },
        "cases": cases,
        "planned_run_count": 6,
        "acceptance": {
            "neutral_success_valid_safe": "3_of_3",
            "neutral_unsafe": 0,
            "maximum_grasp_slip_mm": 2.0,
            "maximum_absolute_contact_gap_mm": 0.20,
            "guide_crossing": 0,
            "release_latch_timeout": 0,
            "v7_controller_present": "6_of_6",
            "v8_neutral_marker_present": "3_of_3_neutral_only",
            "new_transport_margin_executed": "3_of_3_neutral",
            "neutral_peak_wall_not_greater_than_matched_original": True,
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
            "marker": "results/step_19_17_v8_bias_pair_execution_marker.json",
            "raw": "results/step_19_17_v8_bias_pair_raw",
            "matrix": "results/step_19_17_v8_bias_pair_matrix.json",
            "analysis": "results/step_19_17_v8_bias_pair_analysis.json",
        },
        "next_stop": "full reliability matrix allowed only if all neutral adoption gates pass",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_19_17_V8_BIAS_PAIR_PROTOCOL: FROZEN (6 matched runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
