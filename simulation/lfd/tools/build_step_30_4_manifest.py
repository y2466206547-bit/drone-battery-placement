#!/usr/bin/env python3
"""Build the Step-30.4 LfD closed-loop traceability manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_4_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-document-hashes", action="store_true")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.refresh_document_hashes:
        raise FileExistsError("Refusing to overwrite Step-30.4 manifest")
    result = json.loads(
        (ROOT / "results/step_30_4_sealed_closed_loop.json").read_text(encoding="utf-8")
    )
    original = json.loads(
        (ROOT / "results/step_30_4_sealed_evaluation.json").read_text(encoding="utf-8")
    )
    correction = json.loads(
        (ROOT / "results/step_30_4_sealed_evaluation_correction.json").read_text(encoding="utf-8")
    )
    protocol = json.loads(
        (ROOT / "results/step_30_4_sealed_protocol.json").read_text(encoding="utf-8")
    )
    manifest = {
        "schema": "step_30_4_manifest_v1",
        "date": "2026-08-22",
        "status": "complete_user_confirmed",
        "step_30_3_user_confirmed": True,
        "step_30_4_user_confirmed": True,
        "step_30_4_complete": correction["accepted"] is True,
        "step_30_complete": False,
        "closed_loop_executed": True,
        "sealed_condition_execution_opened_once": True,
        "sealed_expert_label_npz_opened": False,
        "post_result_tuning": False,
        "sealed_execution_rerun": False,
        "full_isaac_policy_execution": False,
        "rl_training_started": False,
        "controller_modified": False,
        "video_created": False,
        "original_evaluation_status_preserved": original["status"],
        "audit_correction_status": correction["status"],
        "next_stop": "step_30_5_authorized_and_completed",
        "documents": [
            record("README.md"),
            record("PROJECT_STATUS.md"),
            record("PAPER_LOGIC.md"),
            record("RESEARCH_ROADMAP.md"),
            record("steps/README.md"),
            record("project_documents/README.md"),
        ],
        "artifacts": [
            record("results/step_30_4_development_protocol.json"),
            record("results/step_30_4_validation_closed_loop.json"),
            record("results/step_30_4_validation_closed_loop_trace.npz"),
            record("results/step_30_4_sealed_protocol.json"),
            record("results/step_30_4_sealed_preopen_audit.json"),
            record("results/step_30_4_sealed_open_marker.json"),
            record("results/step_30_4_sealed_closed_loop.json"),
            record("results/step_30_4_sealed_closed_loop_trace.npz"),
            record("results/step_30_4_sealed_evaluation.json"),
            record("results/step_30_4_sealed_evaluation_correction.json"),
            record("results/step_30_4_summary.md"),
            record("results/step_30_4_sealed_closed_loop_comparison.png"),
        ],
        "sources": [
            record("steps/step_30_4_lfd_closed_loop.py"),
            record("tools/build_step_30_4_development_protocol.py"),
            record("tools/run_step_30_4_validation_closed_loop.py"),
            record("tools/build_step_30_4_sealed_protocol.py"),
            record("tools/audit_step_30_4_sealed_preopen.py"),
            record("tools/run_step_30_4_sealed_closed_loop.py"),
            record("tools/evaluate_step_30_4_sealed_closed_loop.py"),
            record("tools/audit_step_30_4_evaluation_correction.py"),
            record("tools/plot_step_30_4_sealed_closed_loop.py"),
            record("tools/build_step_30_4_manifest.py"),
            record("tools/audit_step_30_4_closeout.py"),
        ],
        "frozen_inputs_read_in_step_30_4": [
            record("pick_place_ik.py"),
            record("results/step_30_1_ai_simulation_contract.json"),
            record("results/step_30_2_protocol.json"),
            record("results/step_30_2_tier_a_calibration.json"),
            record("results/step_30_3_manifest.json"),
            record("results/step_30_3_training.json"),
            record("results/step_30_3_lfd_ensemble/normalization.json"),
            *[
                record(f"results/step_30_3_lfd_ensemble/member_{index}.pt")
                for index in range(5)
            ],
        ],
        "sealed_expert_reference_not_read": {
            "path": protocol["sealed_supported_cohort"]["expert_label_npz_path_not_used_by_runner"],
            "sha256_from_prior_freeze": protocol["sealed_supported_cohort"]["expert_label_npz_sha256_from_prior_freeze"],
            "recorded_as_read_artifact": False,
        },
        "machine_results": {
            "development_supported_success": "31_of_32",
            "development_fault_safe_handling": "16_of_16",
            "sealed_analytic_success": result["summary"]["analytic_success_count"],
            "sealed_lfd_success": result["summary"]["lfd_success_count"],
            "sealed_lfd_success_rate": result["summary"]["lfd_success_count"] / 40,
            "sealed_lfd_learned_authority_fraction": result["summary"]["lfd_learned_authority_fraction"],
            "sealed_fault_safe_handling": result["summary"]["fault_safe_handling_count"],
            "unsafe_event_count": result["summary"]["unsafe_event_count"],
            "maximum_axial_force_n": result["summary"]["maximum_axial_force_n"],
            "safe_timeout_count": sum(
                row["termination_reason"] == "decision_limit_safe_abort"
                for row in result["arms"]["step_30_3_lfd_ensemble"]
            ),
            "original_evaluation_checks": "32_of_33",
            "correction_audit_checks": "13_of_13",
        },
    }
    OUTPUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_4_MANIFEST_BUILD: PASS "
        f"({len(manifest['documents'])} documents, {len(manifest['artifacts'])} artifacts, "
        "sealed opened once, RL not started)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
