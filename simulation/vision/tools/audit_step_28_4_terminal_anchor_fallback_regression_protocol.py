#!/usr/bin/env python3
"""Audit the non-statistical terminal-anchor fallback regression protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_4_terminal_anchor_fallback_regression_protocol.json"
OUTPUT = ROOT / "results/step_28_4_terminal_anchor_fallback_regression_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {OUTPUT}")
    protocol = load(PROTOCOL)
    checks: dict[str, bool] = {}

    def require(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(f"Fallback regression audit failed: {name}")

    require(
        "schema_status",
        protocol.get("schema")
        == "step_28_4_terminal_anchor_fallback_regression_protocol_v1"
        and protocol.get("status")
        == "frozen_before_fallback_branch_gpu_regression",
    )
    historical = load(
        ROOT / "results/step_28_4_revised_wider_development_validation_v5.json"
    )["runs"][-1]
    condition = protocol["condition"]
    require(
        "exact_historical_failure_condition",
        condition["historical_source_condition_id"] == "revised_v5_supported_007"
        and condition["run_seed"] == historical["run_seed"] == 286106
        and condition["arguments"] == historical["arguments"]
        and "pre-contact control gate" in historical["result"]
        and historical["state_sequence"] == ["approach_old", "descend_old"],
    )
    replay = load(ROOT / "results/step_28_4_terminal_anchor_replay.json")
    replay_case = next(
        row for row in replay["cases"] if row["case_id"] == "revised_v5_supported_007"
    )
    require(
        "offline_fallback_branch_precondition",
        replay_case["observed_accepted"] is True
        and replay_case["quality_anchor_source"] == "existing_final_route_0250"
        and replay_case["stable_pregrasp_quality_accepted"] is False
        and replay_case["final_route_0250_quality_accepted"] is True
        and replay_case["independent_late_support_count"] >= 1
        and replay_case["accepted_consensus_count"] >= 2
        and replay_case["consensus_mad_mm"] <= 0.30,
    )
    wider = load(
        ROOT / "results/step_28_4_terminal_anchor_wider_adoption_validation.json"
    )
    require(
        "wider_twenty_run_gate_passed_but_fallback_unexercised",
        wider.get("complete") is True
        and wider.get("accepted_for_candidate_adoption") is True
        and len(wider.get("runs", [])) == 20
        and all(
            row["terminal_anchor_evidence"].get("quality_anchor_source")
            == "terminal_pregrasp"
            for row in wider["runs"]
            if row["condition_class"] == "supported_joint"
        ),
    )
    statistical = protocol["statistical_contract"]
    require(
        "excluded_from_all_statistical_denominators",
        statistical["included_in_targeted_twelve_run_denominator"] is False
        and statistical["included_in_wider_twenty_run_denominator"] is False
        and statistical[
            "historical_condition_reuse_is_intentional_branch_regression"
        ]
        is True
        and statistical["cannot_improve_any_frozen_success_rate"] is True,
    )
    require("no_motion_changes", not any(protocol["motion_contract"].values()))
    branch = protocol["required_branch_evidence"]
    require(
        "branch_limits",
        branch["quality_anchor_source"] == "existing_final_route_0250"
        and branch["stable_pregrasp_quality_accepted"] is False
        and branch["final_route_0250_quality_accepted"] is True
        and branch["minimum_independent_late_support"] == 1
        and branch["minimum_total_consensus_support"] == 2
        and branch["maximum_consensus_mad_mm"] == 0.30
        and branch["maximum_abs_fused_raw_y_mm"] == 0.50,
    )
    for name, record in protocol["source_locks"].items():
        path = ROOT / record["path"]
        require(
            f"source_lock_{name}",
            path.is_file() and sha256(path) == record["sha256"],
        )
    require(
        "root_not_yet_adopted",
        sha256(ROOT / "pick_place_ik.py")
        == "7e96bd51e6a058fe97f69760e378efbbe003e69086877dadc152695b2e150673",
    )
    require(
        "outputs_unopened",
        not (
            ROOT / "results/step_28_4_terminal_anchor_fallback_regression_validation.json"
        ).exists()
        and not (
            ROOT
            / "results/development_archive/step_28_4_terminal_anchor_fallback_regression_raw"
        ).exists(),
    )
    output = {
        "schema": "step_28_4_terminal_anchor_fallback_regression_protocol_audit_v1",
        "date": "2026-08-11",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "accepted": all(checks.values()),
        "check_count": len(checks),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_4_FALLBACK_PROTOCOL_AUDIT: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
