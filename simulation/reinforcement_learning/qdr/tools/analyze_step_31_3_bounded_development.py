#!/usr/bin/env python3
"""Apply the frozen Step31.3 candidate ranking and directional gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_3_bounded_protocol.json"
TRAINING = RESULTS / "step_31_3_bounded_training.json"
EVALUATION = RESULTS / "step_31_3_bounded_evaluation.json"
OUTPUT = RESULTS / "step_31_3_bounded_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 analysis already exists")
    protocol = json.loads(PROTOCOL.read_text())
    training = json.loads(TRAINING.read_text())
    evaluation = json.loads(EVALUATION.read_text())
    if not evaluation["passed"]:
        raise RuntimeError("Independent Step31.3 evaluation failed")
    candidate_rows: list[dict[str, object]] = []
    for candidate in protocol["candidates"]:
        candidate_id = candidate["candidate_id"]
        runs = [
            row for row in training["runs"] if row["candidate_id"] == candidate_id
        ]
        seed_rows = []
        for row in runs:
            summary = row["selected_development"]["summary"]
            efficiency = row["selected_paired_efficiency"]
            seed_rows.append(
                {
                    "seed": row["seed"],
                    "selected_environment_steps": row["selected_environment_steps"],
                    "success_count": summary["success_count"],
                    "success_rate": summary["success_rate"],
                    "learned_authority_fraction": summary[
                        "learned_authority_fraction"
                    ],
                    "fault_safe_handling_count": summary[
                        "fault_safe_handling_count"
                    ],
                    "unsafe_event_count": summary["unsafe_event_count"],
                    "maximum_axial_force_n": summary["maximum_axial_force_n"],
                    "paired_decision_reduction_fraction": efficiency[
                        "paired_decision_reduction_fraction"
                    ],
                    "common_success_count": efficiency["common_success_count"],
                    "selected_eligible": row["selected_eligible"],
                }
            )
        reductions = [
            float(row["paired_decision_reduction_fraction"]) for row in seed_rows
        ]
        eligible_seed_count = sum(bool(row["selected_eligible"]) for row in seed_rows)
        candidate_rows.append(
            {
                "candidate_id": candidate_id,
                "demonstration_fraction": candidate["demonstration_fraction"],
                "seed_rows": seed_rows,
                "eligible_seed_count": eligible_seed_count,
                "minimum_seed_success_count": min(
                    int(row["success_count"]) for row in seed_rows
                ),
                "total_success_count": sum(
                    int(row["success_count"]) for row in seed_rows
                ),
                "median_seed_paired_decision_reduction_fraction": float(
                    statistics.median(reductions)
                ),
                "minimum_seed_paired_decision_reduction_fraction": min(reductions),
                "fault_safe_total": sum(
                    int(row["fault_safe_handling_count"]) for row in seed_rows
                ),
                "unsafe_event_count": sum(
                    int(row["unsafe_event_count"]) for row in seed_rows
                ),
            }
        )

    def ranking(row: dict[str, object]) -> tuple[object, ...]:
        return (
            int(row["eligible_seed_count"]),
            int(row["minimum_seed_success_count"]),
            int(row["total_success_count"]),
            float(row["median_seed_paired_decision_reduction_fraction"]),
            float(row["minimum_seed_paired_decision_reduction_fraction"]),
            -float(row["demonstration_fraction"]),
        )

    selected = max(candidate_rows, key=ranking)
    gate = protocol["candidate_selection"]["directional_gate"]
    selected_seed_rows = selected["seed_rows"]
    gate_checks = {
        "both_seeds_selected_nonzero_steps": all(
            int(row["selected_environment_steps"]) > 0 for row in selected_seed_rows
        ),
        "both_seeds_success_at_least_31_of_32": all(
            int(row["success_count"]) >= 31 for row in selected_seed_rows
        ),
        "both_seeds_authority_at_least_0p95": all(
            float(row["learned_authority_fraction"]) >= 0.95
            for row in selected_seed_rows
        ),
        "both_seeds_faults_8_of_8_and_zero_unsafe": all(
            int(row["fault_safe_handling_count"]) == 8
            and int(row["unsafe_event_count"]) == 0
            for row in selected_seed_rows
        ),
        "median_seed_reduction_at_least_0p05": float(
            selected["median_seed_paired_decision_reduction_fraction"]
        )
        >= float(gate["median_seed_paired_decision_reduction_fraction_minimum"]),
        "minimum_seed_reduction_strictly_positive": float(
            selected["minimum_seed_paired_decision_reduction_fraction"]
        )
        > float(
            gate[
                "minimum_seed_paired_decision_reduction_fraction_strictly_greater_than"
            ]
        ),
    }
    directional_pass = all(gate_checks.values())
    payload = {
        "schema": "step_31_3_bounded_analysis_v1",
        "date": "2026-08-27",
        "status": (
            "directional_pass_pending_user_review_before_step31_4"
            if directional_pass
            else "directional_negative_frozen_stop_before_step31_4"
        ),
        "protocol_sha256": sha256(PROTOCOL),
        "training_sha256": sha256(TRAINING),
        "evaluation_sha256": sha256(EVALUATION),
        "candidate_results": candidate_rows,
        "selection_ranking": protocol["candidate_selection"]["ranking"],
        "selected_candidate_id": selected["candidate_id"],
        "selected_candidate": selected,
        "directional_gate_checks": gate_checks,
        "directional_gate_pass": directional_pass,
        "candidate_search_expanded": False,
        "old_or_future_sealed_used": False,
        "formal_step31_4_training_executed": False,
        "next_gate": (
            "user_review_before_step31_4_formal_five_seed_training"
            if directional_pass
            else "user_review_of_directional_negative_no_automatic_retuning"
        ),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        "STEP_31_3_BOUNDED_ANALYSIS: "
        f"{'DIRECTIONAL_PASS' if directional_pass else 'DIRECTIONAL_NEGATIVE'} "
        f"(selected={selected['candidate_id']}, "
        f"success_min={selected['minimum_seed_success_count']}/32, "
        f"median_reduction={selected['median_seed_paired_decision_reduction_fraction']:.2%}, "
        f"unsafe={selected['unsafe_event_count']}, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
