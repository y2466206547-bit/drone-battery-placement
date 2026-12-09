#!/usr/bin/env python3
"""Read-only analysis of Step19.17-v5 development."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v5_development_protocol.json"
MATRIX = ROOT / "results/step_19_17_v5_development_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v5_development_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v5 analysis")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    rows = matrix["runs"]
    candidate = [row for row in rows if row["physical_system"] == "step19_17_v5_candidate_r2"]
    completed = [row for row in candidate if "max_grasp_slip_mm" in row.get("metrics", {})]
    contacts = [contact for row in candidate for contact in row["contacts"]]
    texts = [(row, (ROOT / row["console_log"]).read_text(errors="replace")) for row in candidate]
    transport = [row for row, text in texts if "STEP19_17_V5_NEW_TRANSPORT_MARGIN:" in text]
    controller = [row for row, text in texts if "STEP19_17_V5_HYSTERETIC_UNLOAD:" in text]
    minus = [row for row, text in texts if "direction=away_from_y_minus" in text]
    plus = [row for row, text in texts if "direction=away_from_y_plus" in text]
    frozen = {row["path"]: row["sha256"] for row in protocol["frozen_inputs"]}
    checks = {
        "protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "complete_9": len(rows) == 9 and matrix["complete"],
        "candidate_6": len(candidate) == 6,
        "candidate_success_6": len(candidate) == 6 and all(row["result"] == "SUCCESS" for row in candidate),
        "candidate_valid_6": len(candidate) == 6 and all(row["valid_run"] for row in candidate),
        "candidate_safe_6": len(candidate) == 6 and all(row["safe"] for row in candidate),
        "candidate_slip_at_most_2mm": len(completed) == 6 and all(float(row["metrics"]["max_grasp_slip_mm"]) <= 2.0 for row in completed),
        "all_contacts_and_gap_valid": len(contacts) == 12 and all(abs(contact["signed_total_aperture_gap_mm"]) <= 0.20 for contact in contacts),
        "no_release_latch_timeout": all("release_latch' timed out" not in row["result"] for row in candidate),
        "no_guide_crossing": all("guide boundary" not in row["result"] for row in candidate),
        "new_transport_margin_6": len(transport) == 6,
        "hysteretic_controller_present_6": len(controller) == 6,
        "controlled_dual_sign_logic_audit": json.loads((ROOT / "results/step_19_17_v5_hysteresis_control_audit.json").read_text())["passed"] is True,
        "console_hashes": all(sha256(ROOT / row["console_log"]) == row["console_sha256"] for row in rows),
        "v1_matrix_unchanged": frozen["results/step_19_17_development_matrix.json"] == sha256(ROOT / "results/step_19_17_development_matrix.json"),
        "v2_matrix_unchanged": frozen["results/step_19_17_v2_development_matrix.json"] == sha256(ROOT / "results/step_19_17_v2_development_matrix.json"),
        "v3_matrix_unchanged": frozen["results/step_19_17_v3_development_matrix.json"] == sha256(ROOT / "results/step_19_17_v3_development_matrix.json"),
        "v4_matrix_unchanged": frozen["results/step_19_17_v4_development_matrix.json"] == sha256(ROOT / "results/step_19_17_v4_development_matrix.json"),
        "confirmation_unchanged": frozen["results/step_30_9r2_confirmation_matrix.json"] == sha256(ROOT / "results/step_30_9r2_confirmation_matrix.json"),
    }
    passed = all(checks.values())
    result = {
        "schema": "step_19_17_v5_development_analysis_v1",
        "date": "2026-08-25",
        "passed": passed,
        "classification": "development_accepted" if passed else "complete_negative_v5_candidate",
        "checks": checks,
        "observed_natural_force_directions": {
            "away_from_y_minus_rows": len(minus),
            "away_from_y_plus_rows": len(plus),
            "both_physical_signs_required": False,
        },
        "aggregate": matrix["aggregate"],
        "decision": {
            "v5_adopted_for_gui_candidate": passed,
            "ready_for_gui_review": passed,
            "independent_confirmation_executed": False,
            "step30_complete": False,
            "same_matrix_retune_forbidden": True,
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V5_ANALYSIS: {'PASS' if passed else 'COMPLETE_NEGATIVE'} ({sum(checks.values())}/{len(checks)} gates)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
