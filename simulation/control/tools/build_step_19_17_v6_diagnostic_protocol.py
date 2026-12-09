#!/usr/bin/env python3
"""Freeze the single fresh Step19.17-v6 causal diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v6_diagnostic_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 diagnostic protocol")
    case = {
        "case_id": "step19_17_v6_heavy_low_friction_causal_trace",
        "condition_id": "heavy_low_friction_causal_trace",
        "condition_class": "diagnostic_not_acceptance",
        "physical_system": "step19_17_v5_frozen_with_read_only_v6_trace",
        "visual_method": "parent_preserving_r2",
        "arm": "analytic",
        "seed": 192200,
        "fault": "none",
        "arguments": [
            "--bay-body-translation-error-mm", 0.0, 0.65, -0.12,
            "--new-battery-xy-mm", -0.61, 0.66,
            "--new-battery-yaw-deg", -0.20,
            "--battery-mass", 0.421,
            "--friction-scale", 0.79,
            "--wrist-observation-delay-ms", 96.0,
        ],
    }
    inputs = [
        "pick_place_ik.py",
        "steps/step_19_17_v5_hysteretic_side_force_reliability.py",
        "tools/step_19_17_v5_hysteresis_force_control.py",
        "steps/step_19_17_v6_command_force_diagnostic.py",
        "results/step_19_17_v6_contact_semantics_audit.json",
        "results/step_19_17_v6_diagnostic_definition.md",
        "results/step_19_17_v5_development_matrix.json",
        "results/step_19_17_v5_result_manifest.json",
        "results/step_30_9r2_confirmation_matrix.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    sources = [
        "tools/build_step_19_17_v6_diagnostic_protocol.py",
        "tools/audit_step_19_17_v6_diagnostic_protocol.py",
        "tools/run_step_19_17_v6_diagnostic.py",
        "tools/analyze_step_19_17_v6_diagnostic.py",
    ]
    payload = {
        "schema": "step_19_17_v6_diagnostic_protocol_v1",
        "date": "2026-08-25",
        "status": "frozen_before_single_fresh_diagnostic",
        "scope": "read-only trace over frozen v5; not a v6 controller or success denominator",
        "case": case,
        "planned_run_count": 1,
        "condition_generation": {
            "namespace": "192200",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
        },
        "control_contract": {
            "v5_control_change": False,
            "hard_safety_threshold_change": False,
            "true_bay_or_clearance_control": False,
            "learning_or_visual_change": False,
            "attachment": False,
        },
        "diagnostic_sufficiency": {
            "process_timeout": False,
            "minimum_finite_trace_rows": 20,
            "frozen_v5_controller_marker_required": True,
            "task_success_required": False,
        },
        "frozen_inputs": [record(relative) for relative in inputs],
        "frozen_sources": [record(relative) for relative in sources],
        "execution": {
            "headless": True,
            "max_steps": 40000,
            "timeout_s": 360,
            "completed_case_rerun_forbidden": True,
        },
        "outputs": {
            "marker": "results/step_19_17_v6_diagnostic_execution_marker.json",
            "raw": "results/step_19_17_v6_diagnostic_raw",
            "result": "results/step_19_17_v6_diagnostic_result.json",
            "analysis": "results/step_19_17_v6_diagnostic_analysis.json",
        },
        "next_stop": "after causal analysis; before defining v6 controller",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_19_17_V6_DIAGNOSTIC_PROTOCOL: FROZEN (1 non-acceptance trace)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
