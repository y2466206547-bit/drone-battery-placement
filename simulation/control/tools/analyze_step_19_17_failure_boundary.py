#!/usr/bin/env python3
"""Read-only attribution of the physical failures motivating Step19.17."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "results/step_30_9r2_confirmation_matrix.json"
OUTPUT = ROOT / "results/step_19_17_readonly_failure_boundary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17 readonly diagnosis")
    matrix_hash = sha256(MATRIX)
    matrix = json.loads(MATRIX.read_text())
    rows = {r["case_id"]: r for r in matrix["runs"]}
    slip_id = "step30_9r2_confirm_positive_heavy_low_friction_high_delay_candidate_analytic"
    gap_id = "step30_9r2_confirm_positive_heavy_low_friction_high_delay_candidate_learned"
    crossing_ids = [
        "step30_9r2_confirm_negative_heavy_mixed_friction_baseline_analytic",
        "step30_9r2_confirm_negative_heavy_mixed_friction_candidate_analytic",
    ]
    latch_id = "step30_9r2_confirm_positive_mixed_heavy_baseline_analytic"
    crossing = [rows[x] for x in crossing_ids]
    slip = rows[slip_id]
    gap = rows[gap_id]
    latch = rows[latch_id]
    extraction_log = (ROOT / crossing[1]["console_log"]).read_text()
    target_errors = [float(x) for x in re.findall(r"horizontal extraction:.*?target_Y_error=(-?[0-9.]+) mm", extraction_log)]
    latch_log = (ROOT / latch["console_log"]).read_text()
    filtered_support = [float(x) for x in re.findall(r"z_minus_force_raw/filtered=[0-9.]+/([0-9.]+) N", latch_log)]
    checks = {
        "matrix_unchanged_while_reading": sha256(MATRIX) == matrix_hash,
        "slip_is_parent_preserved": slip["visual_summary"]["r2_branch"] == "accepted_parent_preserved",
        "slip_is_safe_physical_stop": slip["safe"] is True and "slipped in gripper by 6.01 mm" in slip["result"],
        "learned_same_condition_task_success": gap["result"] == "SUCCESS",
        "learned_gap_only_contract_failure": [k for k, v in gap["gates"].items() if not v] == ["corrected_contact_gap"],
        "crossing_pair_same_geometry": len(crossing) == 2 and all("-0.011 mm" in r["result"] for r in crossing),
        "crossing_parent_preserved_when_r2": crossing[1]["visual_summary"]["r2_branch"] == "accepted_parent_preserved",
        "extraction_y_error_accumulated": min(target_errors) <= -1.20,
        "latch_timeout_is_physical": "release_latch' timed out" in latch["result"],
        "latch_filtered_support_above_release_gate": max(filtered_support) > 16.0,
    }
    payload = {
        "schema": "step_19_17_readonly_failure_boundary_v1", "date": "2026-08-25",
        "source_matrix": MATRIX.relative_to(ROOT).as_posix(), "source_matrix_sha256": matrix_hash,
        "passed": all(checks.values()), "checks": checks,
        "observations": {
            "new_transport_slip_mm": 6.01,
            "learned_contact_gap_mm": max(abs(c["signed_total_aperture_gap_mm"]) for c in gap["contacts"]),
            "guide_crossing_mm": -0.011,
            "minimum_logged_extraction_target_y_error_mm": min(target_errors),
            "maximum_logged_latch_filtered_support_force_n": max(filtered_support),
        },
        "attribution": {
            "r2_fallback_caused_failures": False,
            "rl_or_lfd_caused_pairwise_physical_failures": False,
            "physical_subsystems": ["new_pack_friction_transport_margin", "old_pack_guided_extraction_clearance_guard", "old_pack_precenter_support_unload"],
        },
        "repair_constraints": {
            "do_not_change": ["R2", "RL", "LfD", "visual thresholds", "force safety limits", "geometry crossing limit", "sealed results"],
            "may_change": ["in-rating new transport grip force", "earlier conservative extraction clearance hold", "precenter support unloading command"],
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_READONLY_DIAGNOSIS: {'PASS' if payload['passed'] else 'FAIL'} ({sum(checks.values())}/{len(checks)})")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
