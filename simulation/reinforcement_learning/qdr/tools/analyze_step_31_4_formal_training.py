#!/usr/bin/env python3
"""Apply the frozen Step31.4 readiness gate without opening sealed data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4_formal_protocol.json"
TRAINING = RESULTS / "step_31_4_formal_training.json"
EVALUATION = RESULTS / "step_31_4_formal_evaluation.json"
OUTPUT = RESULTS / "step_31_4_formal_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 formal analysis already exists")
    protocol = json.loads(PROTOCOL.read_text())
    training = json.loads(TRAINING.read_text())
    evaluation = json.loads(EVALUATION.read_text())
    if not evaluation["passed"]:
        raise RuntimeError("Independent Step31.4 evaluation failed")
    seed_rows: list[dict[str, object]] = []
    for row in training["runs"]:
        summary = row["selected_development"]["summary"]
        efficiency = row["selected_paired_efficiency"]
        seed_rows.append(
            {
                "seed": row["seed"],
                "initializer_member_index": row["initializer_member_index"],
                "selected_environment_steps": row["selected_environment_steps"],
                "success_count": summary["success_count"],
                "success_rate": summary["success_rate"],
                "learned_authority_fraction": summary["learned_authority_fraction"],
                "fault_safe_handling_count": summary["fault_safe_handling_count"],
                "unsafe_event_count": summary["unsafe_event_count"],
                "maximum_axial_force_n": summary["maximum_axial_force_n"],
                "paired_decision_reduction_fraction": efficiency["paired_decision_reduction_fraction"],
                "median_teacher_minus_candidate_decisions": efficiency["median_teacher_minus_candidate_decisions"],
                "common_success_count": efficiency["common_success_count"],
                "selected_eligible": row["selected_eligible"],
            }
        )
    seed_rows.sort(key=lambda row: int(row["seed"]))
    reductions = [float(row["paired_decision_reduction_fraction"]) for row in seed_rows]
    gate = protocol["formal_readiness_gate"]
    gate_checks = {
        "five_checkpoints_selected": len(seed_rows) == 5,
        "all_positive_environment_steps": all(int(row["selected_environment_steps"]) > 0 for row in seed_rows),
        "all_selected_eligible": all(bool(row["selected_eligible"]) for row in seed_rows),
        "all_success_at_least_31_of_32": all(int(row["success_count"]) >= 31 for row in seed_rows),
        "all_authority_at_least_0p95": all(float(row["learned_authority_fraction"]) >= 0.95 for row in seed_rows),
        "all_development_faults_8_of_8_and_zero_unsafe": all(int(row["fault_safe_handling_count"]) == 8 and int(row["unsafe_event_count"]) == 0 for row in seed_rows),
        "median_seed_reduction_at_least_0p10": statistics.median(reductions) >= float(gate["median_seed_paired_decision_reduction_fraction_minimum"]),
        "minimum_seed_reduction_strictly_positive": min(reductions) > float(gate["minimum_seed_paired_decision_reduction_fraction_strictly_greater_than"]),
    }
    readiness_pass = all(gate_checks.values())
    trajectory_rows = []
    for row in training["runs"]:
        history = row["evaluation_history"]
        trajectory_rows.append(
            {
                "seed": row["seed"],
                "selected_environment_steps": row["selected_environment_steps"],
                "final_80k_success_count": history[-1]["success_count"],
                "final_80k_authority_fraction": history[-1]["learned_authority_fraction"],
                "final_80k_paired_decision_reduction_fraction": history[-1]["paired_decision_reduction_fraction"],
                "minimum_checkpoint_success_count": min(int(point["success_count"]) for point in history),
                "minimum_checkpoint_authority_fraction": min(float(point["learned_authority_fraction"]) for point in history),
            }
        )
    payload = {
        "schema": "step_31_4_formal_analysis_v1", "date": "2026-08-27",
        "status": "formal_training_ready_for_user_review_before_step31_5" if readiness_pass else "formal_training_instability_frozen_stop_before_step31_5",
        "protocol_sha256": sha256(PROTOCOL), "training_sha256": sha256(TRAINING), "evaluation_sha256": sha256(EVALUATION),
        "configuration": {"candidate_id": "demo_fraction_050", "demonstration_fraction": 0.5, "hyperparameter_search_performed": False},
        "seed_rows": seed_rows,
        "aggregate": {
            "eligible_seed_count": sum(bool(row["selected_eligible"]) for row in seed_rows),
            "total_development_success_count": sum(int(row["success_count"]) for row in seed_rows),
            "minimum_seed_success_count": min(int(row["success_count"]) for row in seed_rows),
            "median_seed_paired_decision_reduction_fraction": float(statistics.median(reductions)),
            "minimum_seed_paired_decision_reduction_fraction": min(reductions),
            "development_fault_safe_total": sum(int(row["fault_safe_handling_count"]) for row in seed_rows),
            "unsafe_event_count": sum(int(row["unsafe_event_count"]) for row in seed_rows),
        },
        "formal_readiness_gate_checks": gate_checks,
        "formal_readiness_gate_pass": readiness_pass,
        "training_trajectory_boundaries": trajectory_rows,
        "claim_boundary": "development_selected_formal_checkpoints_only_not_H31_A_to_H31_E_sealed_confirmation",
        "old_or_future_sealed_used": False, "step31_5_executed": False,
        "full_isaac_gui_video_executed": False,
        "next_gate": "user_review_before_step31_5_one_shot_sealed" if readiness_pass else "user_review_of_frozen_formal_training_instability_no_automatic_retuning",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        "STEP_31_4_FORMAL_ANALYSIS: "
        f"{'READY_FOR_SEALED_REVIEW' if readiness_pass else 'FROZEN_INSTABILITY'} "
        f"(eligible={payload['aggregate']['eligible_seed_count']}/5, "
        f"success_min={payload['aggregate']['minimum_seed_success_count']}/32, "
        f"median_reduction={payload['aggregate']['median_seed_paired_decision_reduction_fraction']:.2%}, "
        f"unsafe={payload['aggregate']['unsafe_event_count']}, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
