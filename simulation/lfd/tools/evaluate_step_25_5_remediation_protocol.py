#!/usr/bin/env python3
"""Independently audit the Step-25.5 pre-collection remediation protocol."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_25_5_remediation_protocol.json"
OLD_SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
OUTPUT = RESULTS / "step_25_5_protocol_evaluation.json"


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    rows = protocol["conditions"]
    development = [row for row in rows if row["research_role"] == "development"]
    confirmatory = [row for row in rows if row["research_role"] == "confirmatory"]
    prior_rows = [
        json.loads(line)
        for line in OLD_SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prior_vectors = {
        tuple(row["model_input"]["spatial_temporal_gate_feature_vector"][:0])
        + tuple(
            next(
                item["cli_perturbations"]["bay_body_translation_error_mm"]
                for item in json.loads(
                    (RESULTS / "step_25_2_collection_protocol_v2.json").read_text(
                        encoding="utf-8"
                    )
                )["demonstration_conditions"]
                if item["condition_id"]
                == row["group_metadata_not_model_input"]["condition_id"]
            )
        )
        for row in prior_rows
    }
    new_vectors = [
        tuple(row["cli_perturbations"]["bay_body_translation_error_mm"])
        for row in rows
    ]
    require(protocol["schema"] == "step_25_5_remediation_protocol_v1", "schema")
    require(protocol["status"] == "frozen_before_new_collection", "frozen_status")
    require(len(rows) == 12 and len(development) == 8 and len(confirmatory) == 4, "counts")
    require(len({row["condition_id"] for row in rows}) == 12, "unique_ids")
    require(len({row["seed"] for row in rows}) == 12, "unique_seeds")
    require(len(set(new_vectors)) == 12, "unique_new_vectors")
    require(not set(new_vectors) & prior_vectors, "no_prior_condition_reuse")
    require(
        set(protocol["immutable_predecessors"]["old_test_condition_ids"])
        == {
            "test_unseen_y_pos_0p60_z_neg_0p20",
            "test_unseen_y_neg_0p60_z_pos_0p20",
            "test_unseen_y_pos_0p55_z_pos_0p16",
            "test_unseen_y_neg_0p55_z_neg_0p16",
        },
        "old_test_ids_frozen",
    )
    for name, value in protocol["non_negotiable_isolation"].items():
        if name.startswith("old_test_used") or name.startswith("confirmatory_used"):
            require(value is False, f"isolation_{name}")
    require(
        protocol["non_negotiable_isolation"][
            "confirmatory_conditions_sealed_before_collection"
        ]
        is True,
        "confirmatory_presealed",
    )
    require(
        protocol["non_negotiable_isolation"]["confirmatory_opening_count_max"] == 1,
        "confirmatory_open_once",
    )
    require(
        protocol["collection_contract"]["planned_unique_observations"] == 216
        and protocol["collection_contract"]["minimum_unique_observations"] == 192,
        "sample_contract",
    )
    require(
        protocol["collection_contract"]["new_mechanical_actions"] == 0
        and protocol["collection_contract"]["safety_thresholds_changed"] is False
        and protocol["collection_contract"]["learned_output_controls_robot"] is False,
        "control_safety_boundary",
    )
    require(
        all(
            row["environment_truth_available_to_model"] is False
            and row["planned_unique_observations"] == 18
            and row["minimum_unique_observations"] == 16
            for row in rows
        ),
        "condition_contracts",
    )
    acceptance = protocol["confirmatory_acceptance"]
    require(
        acceptance["all_expert_accept_samples_must_be_covered"] is True
        and acceptance["vector_mae_mm_max"] == 0.20
        and acceptance["vector_p95_mm_max"] == 0.40
        and acceptance["all_eight_offline_faults_return_zero_shadow_control"] is True,
        "acceptance_not_relaxed",
    )
    result = {
        "schema": "step_25_5_protocol_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "development_conditions": len(development),
        "confirmatory_conditions": len(confirmatory),
        "old_test_reused": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_25_5_PROTOCOL_EVALUATION: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
