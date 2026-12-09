#!/usr/bin/env python3
"""Build the three current Step-29 traceability manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item(relative: str) -> dict[str, str]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha(path)}


def write(name: str, value: dict) -> None:
    path = RESULTS / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    protocol = json.loads((RESULTS / "step_29_unified_ablation_protocol.json").read_text())
    audit = json.loads((RESULTS / "step_29_unified_ablation_protocol_audit.json").read_text())
    preflight = json.loads((RESULTS / "step_29_five_arm_compatibility_preflight_validation.json").read_text())
    validation_path = RESULTS / "step_29_unified_ablation_validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.is_file() else {"runs": [], "complete": False}
    analysis_path = RESULTS / "step_29_unified_ablation_analysis.json"
    analysis = json.loads(analysis_path.read_text()) if analysis_path.is_file() else {"accepted": False}
    completed = len(validation["runs"])
    step_complete = bool(
        completed == 200
        and validation.get("complete") is True
        and validation.get("zero_unsafe") is True
        and validation.get("all_expected_contracts") is True
        and analysis.get("accepted") is True
        and analysis.get("formal_run_count") == 200
    )
    common = {
        "date": "2026-08-14",
        "status": "complete" if step_complete else ("formal_gpu_partial" if completed else "protocol_frozen_formal_gpu_not_opened"),
        "step_29_complete": step_complete,
        "formal_execution_opened": bool(completed),
        "formal_completed_run_count": completed,
        "formal_planned_run_count": 200,
        "video_created": False,
        "current_controller": item("pick_place_ik.py"),
        "five_main_documents": [
            item("README.md"), item("PROJECT_STATUS.md"), item("PAPER_LOGIC.md"),
            item("RESEARCH_ROADMAP.md"), item("steps/README.md"),
        ],
    }
    write("step_29_definition_manifest.json", {
        "schema": "step_29_definition_manifest_v1", **common,
        "definition": item("results/step_29_definition.md"),
        "comparison_arm_count": 5,
        "shared_single_wrist_camera": True,
        "absolute_zero_penetration_contract": True,
    })
    write("step_29_protocol_manifest.json", {
        "schema": "step_29_protocol_manifest_v1", **common,
        "protocol": item("results/step_29_unified_ablation_protocol.json"),
        "protocol_summary": item("results/step_29_unified_ablation_protocol_summary.md"),
        "protocol_audit": item("results/step_29_unified_ablation_protocol_audit.json"),
        "protocol_audit_accepted": audit["accepted"],
        "protocol_audit_check_count": audit["check_count"],
        "sampling_seed": protocol["sampling_contract"]["sampling_seed"],
        "condition_count": len(protocol["conditions"]),
        "arm_count": protocol["sampling_contract"]["arm_count"],
    })
    write("step_29_execution_manifest.json", {
        "schema": "step_29_execution_manifest_v1", **common,
        "compatibility_preflight": item("results/step_29_five_arm_compatibility_preflight_validation.json"),
        "compatibility_preflight_complete": preflight["complete"],
        "compatibility_preflight_accepted": preflight["accepted"],
        "compatibility_preflight_formal_denominator": preflight["formal_denominator"],
        "formal_raw_output": protocol["raw_output"],
        "formal_validation_output": protocol["validation_output"],
        "formal_raw_output_exists": (ROOT / protocol["raw_output"]).exists(),
        "formal_validation_output_exists": validation_path.is_file(),
        "formal_validation": item("results/step_29_unified_ablation_validation.json") if validation_path.is_file() else None,
        "formal_analysis": item("results/step_29_unified_ablation_analysis.json") if analysis_path.is_file() else None,
        "formal_analysis_accepted": analysis.get("accepted", False),
        "selected_default_arm": analysis.get("selection", {}).get("selected_default_arm"),
        "supported_errors_csv": item("results/step_29_unified_ablation_supported_errors.csv") if step_complete else None,
        "paper_figure": item("results/step_29_unified_ablation_error_distribution.png") if step_complete else None,
        "closeout_summary": item("results/step_29_unified_ablation_closeout_summary.md") if step_complete else None,
        "steps_21_28_evidence_map": item("results/step_29_steps_21_28_evidence_map.md") if step_complete else None,
        "analysis_tool": item("tools/analyze_step_29_unified_ablation.py") if analysis_path.is_file() else None,
        "runner": item("tools/run_step_29_unified_ablation_matrix.py"),
    })
    print(f"STEP_29_MANIFEST_BUILD: PASS (3 manifests, formal progress {completed}/200)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
