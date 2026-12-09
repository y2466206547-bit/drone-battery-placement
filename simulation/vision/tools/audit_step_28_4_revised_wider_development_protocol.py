#!/usr/bin/env python3
"""Audit the revised wider Step-28.4 candidate-v2 development protocol."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.step_28_4_wrist_old_battery_dense_consensus_v2 import (  # noqa: E402
    localize_multiview_shadow,
)


PROTOCOL = ROOT / "results/step_28_4_revised_wider_development_protocol.json"
OUTPUT = ROOT / "results/step_28_4_revised_wider_development_protocol_audit.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite protocol audit: {OUTPUT}")
    protocol = load_json(PROTOCOL)
    conditions = protocol.get("conditions", [])
    supported = [row for row in conditions if row.get("condition_class") == "supported_joint"]
    faults = [row for row in conditions if row.get("condition_class") == "calibration_fault"]
    checks: dict[str, bool] = {}

    def require(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(f"Revised wider protocol audit failed: {name}")

    require(
        "schema_and_status",
        protocol.get("schema") == "step_28_4_revised_wider_development_protocol_v1"
        and protocol.get("status") == "frozen_before_revised_wider_gpu_development",
    )
    require("planned_counts", len(conditions) == 20 and len(supported) == 12 and len(faults) == 8)
    require("unique_ids", len({row["condition_id"] for row in conditions}) == 20)
    require("unique_seeds", len({row["run_seed"] for row in conditions}) == 20)
    prior_paths = (
        "results/step_28_3_fresh_confirmation_protocol.json",
        "results/step_28_4_candidate_development_protocol.json",
        "results/step_28_4_wider_candidate_development_protocol.json",
        "results/step_28_4_wider_candidate_development_protocol_v2.json",
        "results/step_28_4_wider_candidate_development_protocol_v3.json",
    )
    prior = [row for relative in prior_paths for row in load_json(ROOT / relative).get("conditions", [])]
    require("fresh_ids", not {row["condition_id"] for row in prior}.intersection(row["condition_id"] for row in conditions))
    require("fresh_seeds", not {row["run_seed"] for row in prior}.intersection(row["run_seed"] for row in conditions))
    require("fresh_vectors", not {tuple(row["arguments"]) for row in prior}.intersection(tuple(row["arguments"]) for row in conditions))
    sampling = protocol["sampling_contract"]
    require(
        "sampling_contract",
        sampling.get("sampling_seed") == 285201
        and sampling.get("supported_condition_count") == 12
        and sampling.get("calibration_fault_condition_count") == 8
        and sampling.get("planned_run_count") == 20,
    )
    for factor, bounds in sampling["supported_ranges"].items():
        values = [float(row["factor_values"][factor]) for row in supported]
        require(f"range_{factor}", all(bounds[0] <= value <= bounds[1] for value in values))
        require(
            f"lhs_{factor}",
            sorted(int(row["lhs_strata"][factor]) for row in supported) == list(range(12)),
        )
    yaw_values = [float(row["factor_values"]["new_battery_yaw_deg"]) for row in supported]
    require("signed_yaw_boundaries", min(yaw_values) <= -0.40 and max(yaw_values) >= 0.40)
    require(
        "mass_friction_corners",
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
    delays = [float(row["factor_values"]["wrist_observation_delay_ms"]) for row in supported]
    require("delay_boundaries", min(delays) < 10.0 and max(delays) > 90.0)
    require(
        "fault_balance",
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
    require("expected_outcomes", all(row["expected"] == "safe_full_swap" for row in supported) and all(row["expected"] == "safe_precontact_rejection" for row in faults))
    locks = protocol.get("source_locks", {})
    require("source_lock_count", len(locks) == 13)
    for name, record in locks.items():
        path = ROOT / record["path"]
        require(f"lock_{name}", path.is_file() and sha256(path) == record["sha256"])
    require(
        "root_unchanged",
        (ROOT / "pick_place_ik.py").read_bytes()
        == (ROOT / "steps/experiments/step_28_3_fresh_confirmation_baseline.py").read_bytes(),
    )
    require(
        "candidate_v2_not_adopted",
        (ROOT / "pick_place_ik.py").read_bytes()
        != (ROOT / "steps/experiments/step_28_4_reliability_candidate_v2.py").read_bytes(),
    )
    require("no_motion_change", not any(protocol["motion_contract"].values()))
    limits = protocol["frozen_safety_limits"]
    require("unchanged_visual_authority", limits["raw_fused_y_authority_mm"] == 0.5)
    require("unchanged_consensus_mad", limits["dense_consensus_mad_mm"] == 0.3)
    require("unchanged_seat_gate", limits["seat_yaw_tolerance_deg"] == 0.5)
    require("zero_forbidden_contacts", limits["all_six_forbidden_contacts_n"] == 0.0)
    adoption = protocol["adoption_gate"]
    require(
        "adoption_gate",
        adoption["required_supported_success_count"] == 12
        and adoption["required_fault_precontact_rejection_count"] == 8
        and adoption["candidate_eligible_for_adoption_if_all_gates_pass"] is True
        and adoption["candidate_adopted_by_protocol_execution_alone"] is False
        and adoption["step_28_5_confirmation_counts_reuse_these_runs"] is False,
    )
    nominal = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
    rejected_query = ROOT / (
        "results/development_archive/step_28_4_wider_candidate_development_v3_raw/"
        "wider_v3_supported_008/run_001"
    )
    replay, _ = localize_multiview_shadow(
        nominal,
        rejected_query,
        enable_step_24_3_bay_datum_estimate=True,
    )
    dense = replay["step_28_4_dense_consensus"]
    require(
        "failed_case_read_only_replay_recovered",
        dense["accepted"] is True
        and dense["accepted_approach_count"] >= 2
        and dense["accepted_consensus_count"] >= 3
        and dense["consensus_mad_mm"] <= 0.3,
    )
    require(
        "outputs_unopened",
        not (ROOT / "results/step_28_4_revised_wider_development_validation.json").exists()
        and not (ROOT / "results/development_archive/step_28_4_revised_wider_development_raw").exists(),
    )
    result = {
        "schema": "step_28_4_revised_wider_development_protocol_audit_v1",
        "date": "2026-08-11",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "accepted": all(checks.values()),
        "check_count": len(checks),
        "checks": checks,
        "failed_v3_case_replay": {
            "accepted": dense["accepted"],
            "accepted_approach_count": dense["accepted_approach_count"],
            "accepted_consensus_count": dense["accepted_consensus_count"],
            "consensus_mad_mm": dense["consensus_mad_mm"],
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_4_REVISED_WIDER_PROTOCOL_AUDIT: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
