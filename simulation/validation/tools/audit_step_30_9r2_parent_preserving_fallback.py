#!/usr/bin/env python3
"""Offline invariance, recovery, and branch audit for Step30.9-R2."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import step_28_4_wrist_old_battery_terminal_anchor_consensus as parent
from tools import step_30_9r2_parent_preserving_fallback as r2


REFERENCE = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
STEP30_9_PROTOCOL = ROOT / "results/step_30_9_protocol.json"
STEP30_9_MATRIX = ROOT / "results/step_30_9_sealed_matrix.json"
STEP30_9_RAW = ROOT / "results/step_30_9_sealed_raw"
R1_MATRIX = ROOT / "results/step_30_9r1_development_matrix.json"
R1_RAW = ROOT / "results/step_30_9r1_development_raw"
OUTPUT = ROOT / "results/step_30_9r2_offline_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def localize(function, query: Path) -> dict:
    result, _ = function(
        REFERENCE, query, enable_step_24_3_bay_datum_estimate=True
    )
    return result


def _synthetic(accepted: bool, reasons: list[str], correction: float = 0.0) -> dict:
    return {
        "algorithm": "synthetic_parent",
        "trajectory": {"added_waypoint": False},
        "step_24_3_bay_datum_estimate": {
            "accepted": accepted,
            "rejection_reasons": reasons,
            "suggested_correction_world_yz_mm": [correction, 0.0],
            "applied_to_control": False,
        },
    }


def branch_unit_audit() -> list[dict]:
    rows = []
    parent_accept = _synthetic(True, [], 0.1234)
    with patch.object(r2.parent, "localize_multiview_shadow", return_value=(deepcopy(parent_accept), {})), patch.object(
        r2.r1, "localize_multiview_shadow", side_effect=AssertionError("fallback called")
    ):
        result, _ = r2.localize_multiview_shadow(Path("nominal"), Path("query"), enable_step_24_3_bay_datum_estimate=True)
    rows.append({
        "case_id": "accepted_parent_not_call_fallback",
        "passed": result["step_24_3_bay_datum_estimate"] == parent_accept["step_24_3_bay_datum_estimate"]
        and result["step_30_9r2_parent_preserving_fallback"]["branch"] == "accepted_parent_preserved",
    })

    parent_other = _synthetic(False, ["finite_yz_correction", r2.SOLE_FALLBACK_REJECTION])
    with patch.object(r2.parent, "localize_multiview_shadow", return_value=(deepcopy(parent_other), {})), patch.object(
        r2.r1, "localize_multiview_shadow", side_effect=AssertionError("fallback called")
    ):
        result, _ = r2.localize_multiview_shadow(Path("nominal"), Path("query"), enable_step_24_3_bay_datum_estimate=True)
    rows.append({
        "case_id": "multiple_parent_rejections_not_call_fallback",
        "passed": result["step_24_3_bay_datum_estimate"] == parent_other["step_24_3_bay_datum_estimate"]
        and result["step_30_9r2_parent_preserving_fallback"]["branch"] == "non_anchor_parent_rejection_preserved",
    })

    parent_sole = _synthetic(False, [r2.SOLE_FALLBACK_REJECTION])
    fallback_accept = _synthetic(True, [], -0.1111)
    fallback_accept["step_30_9r1_late_route_consensus"] = {
        "accepted_labels": ["0220", "0230"], "gates": {"strict": True}
    }
    with patch.object(r2.parent, "localize_multiview_shadow", return_value=(deepcopy(parent_sole), {})), patch.object(
        r2.r1, "localize_multiview_shadow", return_value=(deepcopy(fallback_accept), {})
    ):
        result, _ = r2.localize_multiview_shadow(Path("nominal"), Path("query"), enable_step_24_3_bay_datum_estimate=True)
    rows.append({
        "case_id": "sole_anchor_rejection_accepts_strict_fallback",
        "passed": result["step_24_3_bay_datum_estimate"] == fallback_accept["step_24_3_bay_datum_estimate"]
        and result["step_30_9r2_parent_preserving_fallback"]["branch"] == "sole_anchor_rejection_recovered_by_r1",
    })

    fallback_reject = _synthetic(False, ["minimum_two_strict_late_route_views"])
    fallback_reject["step_30_9r1_late_route_consensus"] = {
        "accepted_labels": [], "gates": {"strict": False}
    }
    with patch.object(r2.parent, "localize_multiview_shadow", return_value=(deepcopy(parent_sole), {})), patch.object(
        r2.r1, "localize_multiview_shadow", return_value=(deepcopy(fallback_reject), {})
    ):
        result, _ = r2.localize_multiview_shadow(Path("nominal"), Path("query"), enable_step_24_3_bay_datum_estimate=True)
    rows.append({
        "case_id": "failed_fallback_preserves_parent_rejection",
        "passed": result["step_24_3_bay_datum_estimate"] == parent_sole["step_24_3_bay_datum_estimate"]
        and result["step_30_9r2_parent_preserving_fallback"]["branch"] == "sole_anchor_rejection_fallback_failed_parent_rejection_preserved",
    })
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R2 offline audit")
    original_protocol_hash = sha256(STEP30_9_PROTOCOL)
    original_matrix_hash = sha256(STEP30_9_MATRIX)
    r1_matrix_hash = sha256(R1_MATRIX)

    original = json.loads(STEP30_9_MATRIX.read_text(encoding="utf-8"))
    original_rows = []
    for run in original["runs"]:
        if run["condition_class"] != "supported":
            continue
        query = STEP30_9_RAW / run["case_id"] / "camera"
        parent_result = localize(parent.localize_multiview_shadow, query)
        candidate = localize(r2.localize_multiview_shadow, query)
        parent_datum = parent_result["step_24_3_bay_datum_estimate"]
        candidate_datum = candidate["step_24_3_bay_datum_estimate"]
        evidence = candidate["step_30_9r2_parent_preserving_fallback"]
        if parent_datum["accepted"]:
            passed = (
                candidate_datum == parent_datum
                and evidence["branch"] == "accepted_parent_preserved"
                and evidence["fallback_invoked"] is False
            )
        else:
            passed = (
                parent_datum["rejection_reasons"] == [r2.SOLE_FALLBACK_REJECTION]
                and candidate_datum["accepted"] is True
                and evidence["branch"] == "sole_anchor_rejection_recovered_by_r1"
            )
        original_rows.append({
            "case_id": run["case_id"],
            "parent_accepted": parent_datum["accepted"],
            "parent_rejection_reasons": parent_datum["rejection_reasons"],
            "r2_accepted": candidate_datum["accepted"],
            "r2_branch": evidence["branch"],
            "parent_datum_exactly_preserved": candidate_datum == parent_datum,
            "passed": passed,
        })

    r1_payload = json.loads(R1_MATRIX.read_text(encoding="utf-8"))
    r1_rows = []
    for run in r1_payload["runs"]:
        if run["condition_class"] != "supported" or run["visual_method"] != "late_route_consensus_r1":
            continue
        query = R1_RAW / run["case_id"] / "camera"
        parent_result = localize(parent.localize_multiview_shadow, query)
        candidate = localize(r2.localize_multiview_shadow, query)
        parent_datum = parent_result["step_24_3_bay_datum_estimate"]
        candidate_datum = candidate["step_24_3_bay_datum_estimate"]
        evidence = candidate["step_30_9r2_parent_preserving_fallback"]
        passed = bool(
            parent_datum["accepted"] is True
            and candidate_datum == parent_datum
            and evidence["branch"] == "accepted_parent_preserved"
        )
        r1_rows.append({
            "case_id": run["case_id"],
            "original_r1_task_result": run["result"],
            "parent_correction_y_mm": parent_datum["suggested_correction_world_yz_mm"][0],
            "r2_branch": evidence["branch"],
            "parent_datum_exactly_preserved": candidate_datum == parent_datum,
            "passed": passed,
        })

    unit_rows = branch_unit_audit()
    source_unchanged = bool(
        sha256(STEP30_9_PROTOCOL) == original_protocol_hash
        and sha256(STEP30_9_MATRIX) == original_matrix_hash
        and sha256(R1_MATRIX) == r1_matrix_hash
    )
    passed = all(row["passed"] for row in original_rows + r1_rows + unit_rows) and source_unchanged
    output = {
        "schema": "step_30_9r2_offline_audit_v1",
        "date": "2026-08-25",
        "classification": "readonly_invariance_and_mechanism_audit_not_new_success_rate",
        "original_step30_9_protocol_sha256": original_protocol_hash,
        "original_step30_9_matrix_sha256": original_matrix_hash,
        "r1_development_matrix_sha256": r1_matrix_hash,
        "source_results_modified": not source_unchanged,
        "original_step30_9_rows": original_rows,
        "r1_development_packet_rows": r1_rows,
        "synthetic_branch_rows": unit_rows,
        "aggregate": {
            "original_parent_accepted_exactly_preserved": sum(row["parent_accepted"] and row["parent_datum_exactly_preserved"] for row in original_rows),
            "original_parent_accepted_count": sum(row["parent_accepted"] for row in original_rows),
            "original_sole_anchor_rejections_recovered": sum((not row["parent_accepted"]) and row["r2_accepted"] for row in original_rows),
            "original_parent_rejected_count": sum(not row["parent_accepted"] for row in original_rows),
            "r1_development_parent_packets_exactly_preserved": sum(row["parent_datum_exactly_preserved"] for row in r1_rows),
            "r1_development_packet_count": len(r1_rows),
            "synthetic_branch_pass": sum(row["passed"] for row in unit_rows),
            "synthetic_branch_count": len(unit_rows),
        },
        "passed": passed,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"STEP_30_9R2_OFFLINE_AUDIT: {'PASS' if passed else 'FAIL'} "
        f"(original={sum(row['passed'] for row in original_rows)}/{len(original_rows)}, "
        f"r1_packets={sum(row['passed'] for row in r1_rows)}/{len(r1_rows)}, "
        f"branches={sum(row['passed'] for row in unit_rows)}/{len(unit_rows)})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
