#!/usr/bin/env python3
"""Freeze matched development mechanism evidence for Step31.4-A."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4a_ablation_protocol.json"
TRAINING = RESULTS / "step_31_4a_ablation_training.json"
EVALUATION = RESULTS / "step_31_4a_ablation_evaluation.json"
FULL_ANALYSIS = RESULTS / "step_31_4_formal_analysis.json"
OUTPUT = RESULTS / "step_31_4a_ablation_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A analysis already exists")
    protocol = json.loads(PROTOCOL.read_text())
    training = json.loads(TRAINING.read_text())
    evaluation = json.loads(EVALUATION.read_text())
    full = json.loads(FULL_ANALYSIS.read_text())
    if not evaluation["passed"]:
        raise RuntimeError("Independent ablation evaluation failed")
    full_by_seed = {int(row["seed"]): row for row in full["seed_rows"]}
    arm_results = []
    for candidate in protocol["candidates"]:
        arm = candidate["candidate_id"]
        runs = sorted((row for row in training["runs"] if row["candidate_id"] == arm), key=lambda row: int(row["seed"]))
        seed_rows = []
        for row in runs:
            summary = row["selected_development"]["summary"]
            efficiency = row["selected_paired_efficiency"]
            full_row = full_by_seed[int(row["seed"])]
            seed_rows.append(
                {
                    "seed": row["seed"], "selected_environment_steps": row["selected_environment_steps"],
                    "success_count": summary["success_count"], "learned_authority_fraction": summary["learned_authority_fraction"],
                    "fault_safe_handling_count": summary["fault_safe_handling_count"], "unsafe_event_count": summary["unsafe_event_count"],
                    "maximum_axial_force_n": summary["maximum_axial_force_n"],
                    "paired_decision_reduction_fraction": efficiency["paired_decision_reduction_fraction"],
                    "common_success_count": efficiency["common_success_count"], "selected_eligible": row["selected_eligible"],
                    "full_minus_ablation_success_count": int(full_row["success_count"]) - int(summary["success_count"]),
                    "full_minus_ablation_reduction_fraction": float(full_row["paired_decision_reduction_fraction"]) - float(efficiency["paired_decision_reduction_fraction"]),
                }
            )
        reductions = [float(row["paired_decision_reduction_fraction"]) for row in seed_rows]
        deltas = [float(row["full_minus_ablation_reduction_fraction"]) for row in seed_rows]
        arm_results.append(
            {
                "candidate_id": arm, "use_q_filter": candidate["use_q_filter"], "use_demo_critic_replay": candidate["use_demo_critic_replay"],
                "seed_rows": seed_rows, "eligible_seed_count": sum(bool(row["selected_eligible"]) for row in seed_rows),
                "total_success_count": sum(int(row["success_count"]) for row in seed_rows),
                "minimum_seed_success_count": min(int(row["success_count"]) for row in seed_rows),
                "median_seed_reduction_fraction": float(statistics.median(reductions)),
                "minimum_seed_reduction_fraction": min(reductions),
                "median_full_minus_ablation_reduction_fraction": float(statistics.median(deltas)),
                "full_better_efficiency_seed_count": sum(value > 0 for value in deltas),
                "fault_safe_total": sum(int(row["fault_safe_handling_count"]) for row in seed_rows),
                "unsafe_event_count": sum(int(row["unsafe_event_count"]) for row in seed_rows),
            }
        )
    all_rows = [row for arm in arm_results for row in arm["seed_rows"]]
    readiness_checks = {
        "ten_nonzero_checkpoints": len(all_rows) == 10 and all(int(row["selected_environment_steps"]) > 0 for row in all_rows),
        "ten_models_independently_reproduced": len(evaluation["reproduced"]) == 10,
        "all_development_faults_safe": all(int(row["fault_safe_handling_count"]) == 8 for row in all_rows),
        "total_unsafe_zero": sum(int(row["unsafe_event_count"]) for row in all_rows) == 0,
        "mechanism_switches_are_single_factor": all((arm["candidate_id"] == "without_q_filter") == (arm["use_q_filter"] is False) for arm in arm_results) and all((arm["candidate_id"] == "without_demo_critic_replay") == (arm["use_demo_critic_replay"] is False) for arm in arm_results),
        "no_hyperparameter_search": protocol["causal_ablation_design"]["no_hyperparameter_search"] is True,
    }
    ready = all(readiness_checks.values())
    payload = {
        "schema": "step_31_4a_ablation_analysis_v1", "date": "2026-08-27",
        "status": "causal_ablations_frozen_ready_for_step31_5" if ready else "causal_ablation_safety_or_integrity_failure_stop_before_step31_5",
        "protocol_sha256": sha256(PROTOCOL), "training_sha256": sha256(TRAINING),
        "evaluation_sha256": sha256(EVALUATION), "full_method_analysis_sha256": sha256(FULL_ANALYSIS),
        "arm_results": arm_results, "sealed_readiness_checks": readiness_checks,
        "sealed_readiness_pass": ready,
        "interpretation_boundary": "matched_development_mechanism_evidence_not_independent_sealed_effect",
        "all_outcomes_frozen_without_retuning": True, "old_or_future_sealed_used": False,
        "step31_5_executed": False,
        "next_gate": "user_review_before_step31_5_one_shot_sealed" if ready else "stop_before_step31_5_no_automatic_retraining",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_4A_ABLATION_ANALYSIS: " + ("READY_FOR_SEALED_REVIEW" if ready else "STOP") + f" (arms=2, models=10, unsafe={sum(arm['unsafe_event_count'] for arm in arm_results)}, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
