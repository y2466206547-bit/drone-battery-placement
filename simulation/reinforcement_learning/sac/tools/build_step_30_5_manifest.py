#!/usr/bin/env python3
"""Build the Step-30.5 tuned scratch-SAC manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_5_manifest.json"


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
        raise FileExistsError("Refusing to overwrite Step-30.5 manifest")
    training = json.loads((ROOT / "results/step_30_5_training_v4.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "results/step_30_5_evaluation_v4.json").read_text(encoding="utf-8"))
    tuned_audit = json.loads((ROOT / "results/step_30_5_v4_tuned_result_audit.json").read_text(encoding="utf-8"))
    manifest = {
        "schema": "step_30_5_manifest_v2",
        "date": "2026-08-22",
        "status": "complete_tuned_positive_pending_user_review",
        "step_30_4_user_confirmed": True,
        "step_30_5_execution_complete": True,
        "step_30_5_positive_gate_passed": True,
        "step_30_complete": False,
        "scratch_sac_training_started": True,
        "scratch_sac_models_frozen": 5,
        "scratch_sac_learning_qualified_seeds": 5,
        "lfd_initialized_sac_started": False,
        "shared_sealed_conditions_executed": False,
        "full_isaac_policy_execution": False,
        "controller_modified": False,
        "video_created": False,
        "v1_and_v2_protocol_failures_preserved": True,
        "next_stop": "user_review_before_step_30_6",
        "documents": [
            record("README.md"), record("PROJECT_STATUS.md"),
            record("PAPER_LOGIC.md"), record("RESEARCH_ROADMAP.md"),
            record("steps/README.md"), record("project_documents/README.md"),
        ],
        "artifacts": [
            record("results/step_30_5_sac_backend_unit_tests.json"),
            record("results/step_30_5_30_6_shared_sealed_conditions.json"),
            record("results/step_30_5_training_protocol.json"),
            record("results/step_30_5_training_protocol_audit.json"),
            record("results/step_30_5_v1_protocol_failure.json"),
            record("results/step_30_5_training_protocol_v2.json"),
            record("results/step_30_5_training_protocol_v2_audit.json"),
            record("results/step_30_5_v2_protocol_failure.json"),
            record("results/step_30_5_scratch_sac_v2/seed_305000.pt"),
            record("results/step_30_5_training_protocol_v3.json"),
            record("results/step_30_5_training_protocol_v3_audit.json"),
            record("results/step_30_5_training_v3.json"),
            record("results/step_30_5_evaluation_v3.json"),
            record("results/step_30_5_v3_negative_result_audit.json"),
            record("results/step_30_5_scratch_sac_learning_curves.png"),
            record("results/step_30_5_summary.md"),
            *[
                record(f"results/step_30_5_scratch_sac_v3/seed_{seed}.pt")
                for seed in range(305000, 305005)
            ],
            record("results/step_30_5_training_domain_normalization.json"),
            record("results/step_30_5_tuning_protocol.json"),
            record("results/step_30_5_tuning_protocol_audit.json"),
            *[
                record(f"results/step_30_5_tuning_candidate_protocols/{candidate}.json")
                for candidate in ("norm_u4_lr3e4", "norm_u2_lr3e4", "norm_u2_lr1e4")
            ],
            *[
                record(f"results/step_30_5_tuning_{candidate}.json")
                for candidate in ("norm_u4_lr3e4", "norm_u2_lr3e4", "norm_u2_lr1e4")
            ],
            *[
                record(f"results/step_30_5_tuning_{candidate}/seed_{seed}.pt")
                for candidate in ("norm_u4_lr3e4", "norm_u2_lr3e4", "norm_u2_lr1e4")
                for seed in (305100, 305101)
            ],
            record("results/step_30_5_tuning_results.json"),
            record("results/step_30_5_training_protocol_v4.json"),
            record("results/step_30_5_training_protocol_v4_audit.json"),
            record("results/step_30_5_training_v4.json"),
            record("results/step_30_5_evaluation_v4.json"),
            record("results/step_30_5_v4_tuned_result_audit.json"),
            record("results/step_30_5_v3_v4_comparison.png"),
            record("results/step_30_5_summary_v4.md"),
            *[
                record(f"results/step_30_5_scratch_sac_v4/seed_{seed}.pt")
                for seed in range(305000, 305005)
            ],
        ],
        "sources": [
            record("steps/step_30_5_conditions.py"),
            record("steps/step_30_5_safe_residual_sac.py"),
            record("steps/step_30_5_sac_closed_loop.py"),
            record("steps/step_30_5_sac_evaluation.py"),
            record("tools/test_step_30_5_sac_backend.py"),
            record("tools/build_step_30_5_training_protocol.py"),
            record("tools/audit_step_30_5_training_protocol.py"),
            record("tools/train_step_30_5_scratch_sac.py"),
            record("tools/evaluate_step_30_5_scratch_sac.py"),
            record("tools/build_step_30_5_training_protocol_v2.py"),
            record("tools/audit_step_30_5_training_protocol_v2.py"),
            record("tools/train_step_30_5_scratch_sac_v2.py"),
            record("tools/evaluate_step_30_5_scratch_sac_v2.py"),
            record("tools/build_step_30_5_training_protocol_v3.py"),
            record("tools/audit_step_30_5_training_protocol_v3.py"),
            record("tools/train_step_30_5_scratch_sac_v3.py"),
            record("tools/evaluate_step_30_5_scratch_sac_v3.py"),
            record("tools/audit_step_30_5_v3_negative_result.py"),
            record("tools/plot_step_30_5_scratch_sac.py"),
            record("tools/build_step_30_5_tuning_protocol.py"),
            record("tools/audit_step_30_5_tuning_protocol.py"),
            record("tools/run_step_30_5_tuning.py"),
            record("tools/build_step_30_5_training_protocol_v4.py"),
            record("tools/audit_step_30_5_training_protocol_v4.py"),
            record("tools/train_step_30_5_scratch_sac_v4.py"),
            record("tools/evaluate_step_30_5_scratch_sac_v4.py"),
            record("tools/audit_step_30_5_v4_tuned_result.py"),
            record("tools/plot_step_30_5_v3_v4_comparison.py"),
            record("tools/build_step_30_5_manifest.py"),
            record("tools/audit_step_30_5_closeout.py"),
        ],
        "frozen_inputs": [
            record("pick_place_ik.py"),
            record("results/step_30_1_ai_simulation_contract.json"),
            record("results/step_30_2_tier_a_calibration.json"),
            record("results/step_30_3_lfd_ensemble/normalization.json"),
            record("results/step_30_4_manifest.json"),
            record("results/step_30_4_sealed_closed_loop.json"),
            record("results/step_30_4_sealed_evaluation_correction.json"),
        ],
        "machine_results": {
            "environment_steps_total": training["aggregate"]["environment_steps_total"],
            "gradient_updates_total": training["aggregate"]["gradient_updates_total"],
            "learning_qualified_seed_count": 5,
            "steps_to_80_by_seed": [row["steps_to_80_percent_development_success"] for row in training["members"]],
            "median_steps_to_80": training["aggregate"]["median_steps_to_80_percent"],
            "selected_success_counts": training["aggregate"]["selected_success_counts"],
            "selected_learning_authority_fractions": training["aggregate"]["selected_learning_authority_fractions"],
            "fault_safe_handling_each_seed": "8_of_8",
            "unsafe_event_count": training["aggregate"]["unsafe_event_count"],
            "independent_evaluation_checks": f"{evaluation['passed_count']}_of_{evaluation['check_count']}",
            "tuned_result_audit_checks": f"{tuned_audit['passed_count']}_of_{tuned_audit['check_count']}",
            "pre_tuning_v3_negative_preserved": True,
        },
    }
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_5_MANIFEST_BUILD: PASS "
        f"({len(manifest['documents'])} documents, {len(manifest['artifacts'])} artifacts, "
        "tuned_positive=5/5 qualified, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
