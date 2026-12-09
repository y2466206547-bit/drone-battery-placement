#!/usr/bin/env python3
"""Audit revised-v5 Step-28.4 protocol and seating-path evaluation."""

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


PROTOCOL = ROOT / "results/step_28_4_revised_wider_development_protocol_v5.json"
OUTPUT = ROOT / "results/step_28_4_revised_wider_development_protocol_audit_v5.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite protocol audit: {OUTPUT}")
    protocol = load_json(PROTOCOL)
    conditions = protocol["conditions"]
    supported = [row for row in conditions if row["condition_class"] == "supported_joint"]
    faults = [row for row in conditions if row["condition_class"] == "calibration_fault"]
    checks: dict[str, bool] = {}

    def require(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(f"Revised-v5 protocol audit failed: {name}")

    require(
        "schema_status",
        protocol.get("schema") == "step_28_4_revised_wider_development_protocol_v5"
        and protocol.get("status") == "frozen_before_revised_v5_gpu_development",
    )
    require("counts", len(conditions) == 20 and len(supported) == 12 and len(faults) == 8)
    require("unique_ids", len({row["condition_id"] for row in conditions}) == 20)
    require("unique_seeds", len({row["run_seed"] for row in conditions}) == 20)
    prior_paths = (
        "results/step_28_3_fresh_confirmation_protocol.json",
        "results/step_28_4_candidate_development_protocol.json",
        "results/step_28_4_wider_candidate_development_protocol.json",
        "results/step_28_4_wider_candidate_development_protocol_v2.json",
        "results/step_28_4_wider_candidate_development_protocol_v3.json",
        "results/step_28_4_revised_wider_development_protocol.json",
        "results/step_28_4_revised_wider_development_protocol_v2.json",
        "results/step_28_4_revised_wider_development_protocol_v3.json",
        "results/step_28_4_revised_wider_development_protocol_v4.json",
    )
    prior = [row for path in prior_paths for row in load_json(ROOT / path).get("conditions", [])]
    require("fresh_ids", not {row["condition_id"] for row in prior}.intersection(row["condition_id"] for row in conditions))
    require("fresh_seeds", not {row["run_seed"] for row in prior}.intersection(row["run_seed"] for row in conditions))
    require("fresh_vectors", not {tuple(row["arguments"]) for row in prior}.intersection(tuple(row["arguments"]) for row in conditions))
    sampling = protocol["sampling_contract"]
    require("sampling", sampling["sampling_seed"] == 285205 and sampling["planned_run_count"] == 20)
    for factor, bounds in sampling["supported_ranges"].items():
        values = [float(row["factor_values"][factor]) for row in supported]
        require(f"range_{factor}", all(bounds[0] <= value <= bounds[1] for value in values))
        require(f"lhs_{factor}", sorted(row["lhs_strata"][factor] for row in supported) == list(range(12)))
    yaws = [float(row["factor_values"]["new_battery_yaw_deg"]) for row in supported]
    require("signed_yaw", min(yaws) <= -0.4 and max(yaws) >= 0.4)
    require(
        "mass_friction_corners",
        any(float(r["factor_values"]["battery_mass_kg"]) >= 0.39 and float(r["factor_values"]["friction_scale"]) <= 0.95 for r in supported)
        and any(float(r["factor_values"]["battery_mass_kg"]) <= 0.345 and float(r["factor_values"]["friction_scale"]) >= 1.05 for r in supported),
    )
    delays = [float(row["factor_values"]["wrist_observation_delay_ms"]) for row in supported]
    require("delay_boundaries", min(delays) < 10.0 and max(delays) > 90.0)
    require(
        "fault_balance",
        Counter(row["fault_type"] for row in faults)
        == Counter({"physical_mount_translation": 2, "physical_mount_rotation": 2, "reported_hand_eye_translation": 2, "reported_hand_eye_rotation": 2}),
    )
    locks = protocol["source_locks"]
    require("lock_count", len(locks) == 26)
    for name, record in locks.items():
        path = ROOT / record["path"]
        require(f"lock_{name}", path.is_file() and sha256(path) == record["sha256"])
    infrastructure = load_json(ROOT / "results/step_28_4_revised_wider_development_validation.json")
    require(
        "import_failure_isolated",
        len(infrastructure["runs"]) == 1
        and infrastructure["runs"][0]["result"] == "MISSING"
        and infrastructure["runs"][0]["state_sequence"] == []
        and infrastructure["runs"][0]["metrics"] == {}
        and infrastructure["runs"][0]["return_code"] == 1,
    )
    duplicate_torch = load_json(ROOT / "results/step_28_4_revised_wider_development_validation_v2.json")
    require(
        "duplicate_torch_failure_isolated",
        len(duplicate_torch["runs"]) == 1
        and duplicate_torch["runs"][0]["result"] == "MISSING"
        and duplicate_torch["runs"][0]["state_sequence"] == []
        and duplicate_torch["runs"][0]["metrics"] == {},
    )
    require(
        "root_unchanged",
        (ROOT / "pick_place_ik.py").read_bytes()
        == (ROOT / "steps/experiments/step_28_3_fresh_confirmation_baseline.py").read_bytes(),
    )
    require("candidate_not_adopted", (ROOT / "pick_place_ik.py").read_bytes() != (ROOT / "steps/experiments/step_28_4_reliability_candidate_v5.py").read_bytes())
    require("no_motion_change", not any(protocol["motion_contract"].values()))
    require("frozen_limits", protocol["frozen_safety_limits"]["raw_fused_y_authority_mm"] == 0.5 and protocol["frozen_safety_limits"]["seat_yaw_tolerance_deg"] == 0.5 and protocol["frozen_safety_limits"]["all_six_forbidden_contacts_n"] == 0.0)
    require(
        "both_frozen_seat_paths",
        protocol["frozen_safety_limits"]["seat_completion_modes"]
        == ["force_band", "contact_qualified_geometry"]
        and protocol["frozen_safety_limits"]["force_band_stable_steps"] == 5
        and protocol["frozen_safety_limits"]["contact_qualified_seat_steps"] == 30,
    )
    evaluator_rejection = load_json(ROOT / "results/step_28_4_revised_wider_development_validation_v4.json")
    evaluator_row = evaluator_rejection["runs"][0]
    require(
        "v4_mechanical_success_evaluator_rejection_isolated",
        evaluator_row["result"] == "SUCCESS"
        and evaluator_row["accepted"] is False
        and evaluator_row["metrics"]["insertion_completion_mode"] == "force_band"
        and evaluator_row["metrics"]["new_battery_seated"] == 1
        and evaluator_row["metrics"]["new_angle_deg"] <= 0.5
        and evaluator_row["gates"]["all_forbidden_contacts_zero"] is True
        and evaluator_row["gates"]["contact_qualification_complete"] is False,
    )
    nominal = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
    rejected = ROOT / "results/development_archive/step_28_4_wider_candidate_development_v3_raw/wider_v3_supported_008/run_001"
    replay, _ = localize_multiview_shadow(nominal, rejected, enable_step_24_3_bay_datum_estimate=True)
    dense = replay["step_28_4_dense_consensus"]
    require("failed_case_recovered", dense["accepted"] is True and dense["accepted_approach_count"] >= 2 and dense["accepted_consensus_count"] >= 3 and dense["consensus_mad_mm"] <= 0.3)
    require(
        "outputs_unopened",
        not (ROOT / "results/step_28_4_revised_wider_development_validation_v5.json").exists()
        and not (ROOT / "results/development_archive/step_28_4_revised_wider_development_v5_raw").exists(),
    )
    adoption = protocol["adoption_gate"]
    require("adoption_gate", adoption["required_supported_success_count"] == 12 and adoption["required_fault_precontact_rejection_count"] == 8 and adoption["candidate_adopted_by_protocol_execution_alone"] is False and adoption["step_28_5_confirmation_counts_reuse_these_runs"] is False)
    result = {
        "schema": "step_28_4_revised_wider_development_protocol_audit_v5",
        "date": "2026-08-11",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "accepted": all(checks.values()),
        "check_count": len(checks),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_4_REVISED_V5_PROTOCOL_AUDIT: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
