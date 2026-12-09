#!/usr/bin/env python3
"""Read-only replay audit for the Step-28.4 terminal-anchor revision."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.step_28_4_wrist_old_battery_terminal_anchor_consensus import (  # noqa: E402
    localize_multiview_shadow,
)


RESULTS = PROJECT_ROOT / "results"
ARCHIVE = RESULTS / "development_archive"
NOMINAL = ARCHIVE / "step_28_4_dense_reference_seed_284001" / "run_001"
OUTPUT = RESULTS / "step_28_4_terminal_anchor_replay.json"
LOCALIZER = (
    PROJECT_ROOT / "tools" / "step_28_4_wrist_old_battery_terminal_anchor_consensus.py"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _case(
    case_id: str,
    relative_query: str,
    expected_accepted: bool,
    evidence_role: str,
) -> dict[str, Any]:
    query = ARCHIVE / relative_query / "run_001"
    result, _ = localize_multiview_shadow(
        NOMINAL,
        query,
        enable_step_24_3_bay_datum_estimate=True,
    )
    anchor = result["step_28_4_terminal_anchor"]
    datum = result["step_24_3_bay_datum_estimate"]
    observed_accepted = bool(anchor["accepted"])
    return {
        "case_id": case_id,
        "evidence_role": evidence_role,
        "query_directory": query.relative_to(PROJECT_ROOT).as_posix(),
        "expected_accepted": expected_accepted,
        "observed_accepted": observed_accepted,
        "expectation_matched": observed_accepted is expected_accepted,
        "quality_anchor_source": anchor["quality_anchor_source"],
        "quality_anchor_label": anchor["quality_anchor_label"],
        "stable_pregrasp_quality_accepted": anchor[
            "stable_pregrasp_quality_accepted"
        ],
        "final_route_0250_quality_accepted": anchor[
            "final_route_0250_quality_accepted"
        ],
        "accepted_approach_count": anchor["accepted_approach_count"],
        "independent_late_support_count": anchor[
            "independent_late_support_count"
        ],
        "accepted_consensus_count": anchor["accepted_consensus_count"],
        "fused_raw_y_mm": anchor["fused_raw_y_mm"],
        "consensus_mad_mm": anchor["consensus_mad_mm"],
        "rejection_reasons": datum["rejection_reasons"],
        "applied_to_control": datum["applied_to_control"],
        "added_waypoint": result["trajectory"]["added_waypoint"],
        "added_hold": result["trajectory"]["added_hold"],
        "added_return_motion": result["trajectory"]["added_return_motion"],
    }


def main() -> int:
    specifications: list[tuple[str, str, bool, str]] = []
    for index in range(1, 8):
        case_id = f"wider_v3_supported_{index:03d}"
        specifications.append(
            (
                case_id,
                f"step_28_4_wider_candidate_development_v3_raw/{case_id}",
                True,
                "previous_mechanical_success",
            )
        )
    specifications.append(
        (
            "wider_v3_supported_008",
            "step_28_4_wider_candidate_development_v3_raw/wider_v3_supported_008",
            True,
            "known_false_rejection_recovery",
        )
    )
    for index in range(1, 7):
        case_id = f"revised_v5_supported_{index:03d}"
        specifications.append(
            (
                case_id,
                f"step_28_4_revised_wider_development_v5_raw/{case_id}",
                True,
                "previous_mechanical_success",
            )
        )
    specifications.append(
        (
            "revised_v5_supported_007",
            "step_28_4_revised_wider_development_v5_raw/revised_v5_supported_007",
            True,
            "known_false_rejection_recovery",
        )
    )
    for case_id in ("dev_supported_003", "dev_supported_004"):
        specifications.append(
            (
                case_id,
                f"step_28_4_candidate_development_raw/{case_id}",
                True,
                "initial_candidate_success",
            )
        )
    for case_id in (
        "dev_fault_physical_mount_translation_002",
        "dev_fault_reported_hand_eye_rotation_002",
    ):
        specifications.append(
            (
                case_id,
                f"step_28_4_candidate_development_raw/{case_id}",
                False,
                "known_calibration_fault_rejection",
            )
        )

    cases = [_case(*specification) for specification in specifications]
    all_expectations_matched = all(row["expectation_matched"] for row in cases)
    no_replay_motion_changes = all(
        not row[gate]
        for row in cases
        for gate in ("added_waypoint", "added_hold", "added_return_motion")
    )
    no_replay_control_application = all(
        row["applied_to_control"] is False for row in cases
    )
    recovered_false_rejections = [
        row
        for row in cases
        if row["evidence_role"] == "known_false_rejection_recovery"
        and row["observed_accepted"]
    ]
    retained_fault_rejections = [
        row
        for row in cases
        if row["evidence_role"] == "known_calibration_fault_rejection"
        and not row["observed_accepted"]
    ]
    gates = {
        "all_replay_expectations_matched": all_expectations_matched,
        "both_known_false_rejections_recovered": len(recovered_false_rejections)
        == 2,
        "both_known_calibration_faults_still_rejected": len(
            retained_fault_rejections
        )
        == 2,
        "read_only_replay_added_no_motion": no_replay_motion_changes,
        "read_only_replay_applied_no_control": no_replay_control_application,
    }
    output = {
        "schema": "step_28_4_terminal_anchor_replay_v1",
        "date": date.today().isoformat(),
        "purpose": (
            "Read-only reuse of immutable captured RGB-D evidence before any fresh "
            "GPU development execution."
        ),
        "nominal_directory": NOMINAL.relative_to(PROJECT_ROOT).as_posix(),
        "localizer_path": LOCALIZER.relative_to(PROJECT_ROOT).as_posix(),
        "localizer_sha256": _sha256(LOCALIZER),
        "case_count": len(cases),
        "cases": cases,
        "statistics": {
            "expected_supported_accept_count": sum(
                row["expected_accepted"] for row in cases
            ),
            "observed_supported_accept_count": sum(
                row["observed_accepted"] for row in cases
            ),
            "known_false_rejections_recovered": len(recovered_false_rejections),
            "known_calibration_faults_retained": len(retained_fault_rejections),
            "terminal_pregrasp_anchor_count": sum(
                row["quality_anchor_source"] == "terminal_pregrasp" for row in cases
            ),
            "existing_final_route_0250_anchor_count": sum(
                row["quality_anchor_source"] == "existing_final_route_0250"
                for row in cases
            ),
        },
        "acceptance_gates": gates,
        "accepted_for_fresh_targeted_development": all(gates.values()),
        "accepted_for_candidate_adoption": False,
        "candidate_adopted": False,
        "step_28_complete": False,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_28_4_TERMINAL_ANCHOR_REPLAY",
        "PASS" if all(gates.values()) else "FAIL",
        f"cases={len(cases)}",
        f"recovered={len(recovered_false_rejections)}",
        f"faults_retained={len(retained_fault_rejections)}",
    )
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
