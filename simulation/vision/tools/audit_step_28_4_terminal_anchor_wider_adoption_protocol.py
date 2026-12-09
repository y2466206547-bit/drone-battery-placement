#!/usr/bin/env python3
"""Audit the wider Step-28.4 terminal-anchor adoption-boundary protocol."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_4_terminal_anchor_wider_adoption_protocol.json"
OUTPUT = (
    ROOT / "results/step_28_4_terminal_anchor_wider_adoption_protocol_audit.json"
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_conditions() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((ROOT / "results").glob("*protocol*.json")):
        if path in {PROTOCOL, OUTPUT} or "audit" in path.name:
            continue
        try:
            value = load_json(path)
        except (json.JSONDecodeError, TypeError):
            continue
        rows.extend(value.get("conditions", []))
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite protocol audit: {OUTPUT}")
    protocol = load_json(PROTOCOL)
    conditions = protocol["conditions"]
    supported = [
        row for row in conditions if row["condition_class"] == "supported_joint"
    ]
    faults = [
        row for row in conditions if row["condition_class"] == "calibration_fault"
    ]
    checks: dict[str, bool] = {}

    def require(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(f"Terminal-anchor protocol audit failed: {name}")

    require(
        "schema_and_status",
        protocol.get("schema")
        == "step_28_4_terminal_anchor_wider_adoption_protocol_v1"
        and protocol.get("status")
        == "frozen_before_terminal_anchor_wider_gpu_development",
    )
    require(
        "condition_counts",
        len(conditions) == 20 and len(supported) == 12 and len(faults) == 8,
    )
    require("unique_condition_ids", len({row["condition_id"] for row in conditions}) == 20)
    require("unique_run_seeds", len({row["run_seed"] for row in conditions}) == 20)
    prior = prior_conditions()
    require(
        "fresh_condition_ids",
        not {row["condition_id"] for row in prior}.intersection(
            row["condition_id"] for row in conditions
        ),
    )
    require(
        "fresh_run_seeds",
        not {
            row["run_seed"] for row in prior if "run_seed" in row
        }.intersection(
            row["run_seed"] for row in conditions
        ),
    )
    require(
        "fresh_argument_vectors",
        not {tuple(row.get("arguments", [])) for row in prior}.intersection(
            tuple(row["arguments"]) for row in conditions
        ),
    )

    sampling = protocol["sampling_contract"]
    require(
        "sampling_contract",
        sampling["sampling_seed"] == 286601
        and sampling["supported_condition_count"] == 12
        and sampling["calibration_fault_condition_count"] == 8
        and sampling["planned_run_count"] == 20,
    )
    for factor, bounds in sampling["supported_ranges"].items():
        values = [float(row["factor_values"][factor]) for row in supported]
        require(
            f"range_{factor}",
            all(float(bounds[0]) <= value <= float(bounds[1]) for value in values),
        )
        require(
            f"lhs_strata_{factor}",
            sorted(row["lhs_strata"][factor] for row in supported)
            == list(range(12)),
        )
    yaws = [float(row["factor_values"]["new_battery_yaw_deg"]) for row in supported]
    require("signed_yaw_boundary_coverage", min(yaws) <= -0.40 and max(yaws) >= 0.40)
    delays = [
        float(row["factor_values"]["wrist_observation_delay_ms"])
        for row in supported
    ]
    require("delay_boundary_coverage", min(delays) < 10.0 and max(delays) > 90.0)
    require(
        "mass_friction_corner_pairing",
        any(
            float(row["factor_values"]["battery_mass_kg"]) >= 0.39
            and float(row["factor_values"]["friction_scale"]) <= 0.95
            for row in supported
        )
        and any(
            float(row["factor_values"]["battery_mass_kg"]) <= 0.345
            and float(row["factor_values"]["friction_scale"]) >= 1.05
            for row in supported
        ),
    )
    require(
        "one_fault_per_calibration_type",
        Counter(row["fault_type"] for row in faults)
        == Counter(
            {
                "physical_mount_translation": 2,
                "physical_mount_rotation": 2,
                "reported_hand_eye_translation": 2,
                "reported_hand_eye_rotation": 2,
            }
        ),
    )

    locks = protocol["source_locks"]
    require("source_lock_count", len(locks) == 17)
    for name, record in locks.items():
        path = ROOT / record["path"]
        require(
            f"source_lock_{name}",
            path.is_file() and sha256(path) == record["sha256"],
        )

    candidate_v5 = (
        ROOT / "steps/experiments/step_28_4_reliability_candidate_v5.py"
    ).read_text(encoding="utf-8")
    candidate_v6 = (
        ROOT / "steps/experiments/step_28_4_reliability_candidate_v6.py"
    ).read_text(encoding="utf-8")
    restored_v5 = candidate_v6.replace(
        "from tools.step_28_4_wrist_old_battery_terminal_anchor_consensus import (",
        "from tools.step_28_4_wrist_old_battery_dense_consensus_v2 import (",
        1,
    )
    require(
        "candidate_v6_diff_is_exactly_one_localizer_import",
        candidate_v6.count(
            "from tools.step_28_4_wrist_old_battery_terminal_anchor_consensus import ("
        )
        == 1
        and restored_v5 == candidate_v5,
    )
    require(
        "root_controller_remains_frozen_step_28_3",
        sha256(ROOT / "pick_place_ik.py")
        == "7e96bd51e6a058fe97f69760e378efbbe003e69086877dadc152695b2e150673",
    )
    require(
        "candidate_v6_not_adopted",
        (ROOT / "pick_place_ik.py").read_bytes()
        != (
            ROOT / "steps/experiments/step_28_4_reliability_candidate_v6.py"
        ).read_bytes(),
    )
    replay = load_json(ROOT / "results/step_28_4_terminal_anchor_replay.json")
    require(
        "read_only_replay_passed",
        replay.get("case_count") == 19
        and replay.get("accepted_for_fresh_targeted_development") is True
        and replay.get("accepted_for_candidate_adoption") is False
        and replay["statistics"]["known_false_rejections_recovered"] == 2
        and replay["statistics"]["known_calibration_faults_retained"] == 2,
    )
    targeted = load_json(
        ROOT / "results/step_28_4_terminal_anchor_development_validation.json"
    )
    require(
        "targeted_twelve_run_matrix_passed",
        targeted.get("complete") is True
        and targeted.get("accepted_for_wider_adoption_development") is True
        and targeted.get("accepted_for_candidate_adoption") is False
        and targeted.get("statistics", {}).get("completed_run_count") == 12
        and targeted.get("statistics", {}).get("supported_success_count") == 8
        and targeted.get("statistics", {}).get("fault_precontact_rejection_count")
        == 4,
    )
    require(
        "no_motion_contract_changes",
        not any(protocol["motion_contract"].values()),
    )
    limits = protocol["frozen_safety_limits"]
    require(
        "terminal_anchor_limits",
        limits["raw_fused_y_authority_mm"] == 0.50
        and limits["terminal_anchor_consensus_mad_mm"] == 0.30
        and limits["minimum_independent_late_route_support"] == 1
        and limits["minimum_terminal_anchor_total_views"] == 2
        and limits["z_visual_authority_mm"] == 0.0,
    )
    require(
        "frozen_safety_and_seating_limits",
        limits["seat_yaw_tolerance_deg"] == 0.50
        and limits["seat_completion_modes"]
        == ["force_band", "contact_qualified_geometry"]
        and limits["force_band_stable_steps"] == 5
        and limits["contact_qualified_seat_steps"] == 30
        and limits["old_wall_margin_mm"] == 0.20
        and limits["all_six_forbidden_contacts_n"] == 0.0,
    )
    gate = protocol["wider_adoption_gate"]
    require(
        "wider_adoption_gate",
        gate["required_supported_success_count"] == 12
        and gate["required_fault_precontact_rejection_count"] == 8
        and gate["candidate_eligible_for_adoption_if_all_gates_pass"] is True
        and gate["candidate_adopted_by_protocol_execution_alone"] is False
        and gate["step_28_complete_by_protocol_execution_alone"] is False,
    )
    require(
        "development_outputs_unopened",
        not (
            ROOT / "results/step_28_4_terminal_anchor_wider_adoption_validation.json"
        ).exists()
        and not (
            ROOT
            / "results/development_archive/step_28_4_terminal_anchor_wider_adoption_raw"
        ).exists(),
    )

    result = {
        "schema": "step_28_4_terminal_anchor_wider_adoption_protocol_audit_v1",
        "date": "2026-08-11",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "accepted": all(checks.values()),
        "check_count": len(checks),
        "checks": checks,
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"STEP_28_4_TERMINAL_ANCHOR_WIDER_PROTOCOL_AUDIT: PASS ({len(checks)} checks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
