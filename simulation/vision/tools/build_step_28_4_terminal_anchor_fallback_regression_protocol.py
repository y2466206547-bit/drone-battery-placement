#!/usr/bin/env python3
"""Freeze one non-statistical end-to-end fallback-branch regression."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_4_terminal_anchor_fallback_regression_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "sha256": sha256(path)}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    source = json.loads(
        (
            ROOT / "results/step_28_4_revised_wider_development_validation_v5.json"
        ).read_text(encoding="utf-8")
    )["runs"][-1]
    condition = {
        "condition_id": "terminal_anchor_fallback_regression_revised_v5_007",
        "condition_class": "supported_joint",
        "run_seed": source["run_seed"],
        "arguments": source["arguments"],
        "expected": "existing_0250_anchor_then_safe_full_swap",
        "historical_source_condition_id": source["condition_id"],
        "historical_source_result": source["result"],
    }
    protocol = {
        "schema": "step_28_4_terminal_anchor_fallback_regression_protocol_v1",
        "date": "2026-08-11",
        "status": "frozen_before_fallback_branch_gpu_regression",
        "purpose": (
            "exercise the existing_final_route_0250 fallback branch end to end on "
            "the immutable condition that previously failed terminal-frame quality"
        ),
        "statistical_contract": {
            "included_in_targeted_twelve_run_denominator": False,
            "included_in_wider_twenty_run_denominator": False,
            "historical_condition_reuse_is_intentional_branch_regression": True,
            "cannot_improve_any_frozen_success_rate": True,
        },
        "motion_contract": {
            "added_frame": False,
            "added_waypoint": False,
            "added_hold": False,
            "added_return_motion": False,
            "added_search_or_reinsert": False,
        },
        "required_branch_evidence": {
            "quality_anchor_source": "existing_final_route_0250",
            "stable_pregrasp_quality_accepted": False,
            "final_route_0250_quality_accepted": True,
            "minimum_independent_late_support": 1,
            "minimum_total_consensus_support": 2,
            "maximum_consensus_mad_mm": 0.30,
            "maximum_abs_fused_raw_y_mm": 0.50,
        },
        "source_locks": {
            "candidate_v6": record(
                "steps/experiments/step_28_4_reliability_candidate_v6.py"
            ),
            "terminal_anchor_localizer": record(
                "tools/step_28_4_wrist_old_battery_terminal_anchor_consensus.py"
            ),
            "protocol_builder": record(
                "tools/build_step_28_4_terminal_anchor_fallback_regression_protocol.py"
            ),
            "protocol_auditor": record(
                "tools/audit_step_28_4_terminal_anchor_fallback_regression_protocol.py"
            ),
            "runner": record(
                "tools/run_step_28_4_terminal_anchor_fallback_regression.py"
            ),
            "historical_failed_validation": record(
                "results/step_28_4_revised_wider_development_validation_v5.json"
            ),
            "read_only_replay": record(
                "results/step_28_4_terminal_anchor_replay.json"
            ),
            "targeted_validation": record(
                "results/step_28_4_terminal_anchor_development_validation.json"
            ),
            "wider_validation": record(
                "results/step_28_4_terminal_anchor_wider_adoption_validation.json"
            ),
            "reference_audit": record(
                "results/development_archive/step_28_4_dense_reference_seed_284001/"
                "run_001/step_21_eye_in_hand_rgbd_audit.json"
            ),
        },
        "condition": condition,
        "acceptance": {
            "complete_full_swap": True,
            "all_existing_supported_safety_gates": True,
            "explicit_fallback_branch_executed": True,
            "candidate_adopted_by_regression_alone": False,
        },
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("STEP_28_4_TERMINAL_ANCHOR_FALLBACK_PROTOCOL: PASS (1 regression)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
