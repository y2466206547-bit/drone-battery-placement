#!/usr/bin/env python3
"""Read-only causal analysis of the v10/v10-R1 grip-force probes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_19_17_v10r1_integration_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite v10-R1 integration analysis")
    invalid = json.loads((RESULTS / "step_19_17_v10_invalid_execution_diagnosis.json").read_text())
    matrix_path = RESULTS / "step_19_17_v10r1_adaptive_grip_probe_matrix.json"
    matrix = json.loads(matrix_path.read_text())
    protocol_path = RESULTS / "step_19_17_v10r1_adaptive_grip_probe_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    candidates = [row for row in matrix["runs"] if row["grip_arm"] == "adaptive_bounded"]
    controls = [row for row in matrix["runs"] if row["grip_arm"] == "current_50n"]
    v7_text = (ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py").read_text()
    base_text = (ROOT / "pick_place_ik.py").read_text()
    harness_text = (ROOT / "tools/step_19_17_v10_adaptive_grip_diagnostic.py").read_text()
    candidate_logs = [(ROOT / row["console_log"]).read_text() for row in candidates]
    checks = [
        ("v10_predecessor_zero_physical_samples", invalid["physical_sample_count"] == 0),
        ("r1_complete_six_rows", matrix["complete"] and len(matrix["runs"]) == 6),
        ("r1_interpretable_pairs", matrix["interpretable"] and matrix["aggregate"]["exact_pairs"]),
        ("both_arms_safe_three_of_three", sum(row["safe"] for row in candidates) == 3 and sum(row["safe"] for row in controls) == 3),
        ("candidate_zero_reductions", all(row["diagnostic"]["reductions"] == 0 for row in candidates)),
        ("candidate_zero_runtime_drive_updates", all(row["diagnostic"]["runtime_drive_updates"] == 0 for row in candidates)),
        ("candidate_never_below_50n", all(row["diagnostic"]["min_commanded_force_n"] == 50.0 for row in candidates)),
        ("candidate_handoff_three_of_three", all(row["diagnostic"]["load_transfer_handoff"] for row in candidates)),
        ("runtime_handoff_is_235n", all("STEP19_17_V10_LOAD_TRANSFER_HANDOFF: parent_command_force_n=235.0" in text for text in candidate_logs)),
        ("no_adaptive_event_marker", all("STEP19_17_V10_ADAPTIVE_FORCE_EVENT" not in text for text in candidate_logs)),
        ("v7_sets_200mm_transfer_overlap", "base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = 0.200" in v7_text),
        ("base_transfer_commands_235n_max", "force=ROBOTIQ_2F85_MAX_COMMAND_FORCE" in base_text and "ROBOTIQ_2F85_MAX_COMMAND_FORCE = 235.0" in base_text),
        ("adaptive_guard_disables_after_handoff", "ADAPTIVE_ENABLED and not self.old_extraction_load_transfer_executed" in harness_text),
        ("measured_pad_normals_confirm_high_clamp", min(row["diagnostic"]["mean_pad_normal_sum_n"] for row in matrix["runs"]) >= 208.0),
        ("four_preregistered_effect_gates_fail", sum(not value for value in matrix["aggregate"]["advancement_gates"].values()) == 4),
    ]
    passed = all(ok for _, ok in checks)
    payload = {
        "schema": "step_19_17_v10r1_integration_analysis_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(ok for _, ok in checks),
        "check_count": len(checks),
        "classification": "integration_contract_unreachable_not_adaptive_force_effect_test",
        "v10_predecessor": {
            "classification": invalid["status"],
            "invalid_rows": invalid["invalid_rows"],
            "physical_sample_count": invalid["physical_sample_count"],
        },
        "r1": {
            "valid_safe_rows": sum(row["valid_run"] and row["safe"] for row in matrix["runs"]),
            "adaptive_reduction_executed_rows": sum(row["diagnostic"]["reductions"] > 0 for row in candidates),
            "adaptive_runtime_drive_update_rows": sum(row["diagnostic"]["runtime_drive_updates"] > 0 for row in candidates),
            "candidate_maximum_slip_mm": matrix["aggregate"]["maximum_adaptive_slip_mm"],
            "mean_pad_normal_sum_range_n": [
                min(row["diagnostic"]["mean_pad_normal_sum_n"] for row in matrix["runs"]),
                max(row["diagnostic"]["mean_pad_normal_sum_n"] for row in matrix["runs"]),
            ],
            "advancement_gates": matrix["aggregate"]["advancement_gates"],
        },
        "causal_chain": [
            "Frozen v7 sets OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP to 0.200 m.",
            "On the first extract_old parent step, the existing load-transfer condition becomes active and commands the 235 N rated maximum.",
            "The v10 safety contract forbids adaptive override after old_extraction_load_transfer_executed becomes true.",
            "Therefore every candidate records zero reductions and zero adaptive drive updates; the observed pair differences are not an adaptive-force treatment effect.",
        ],
        "interpretation_boundary": "R1 is a valid negative integration result. It does not identify whether a reachable bounded adaptive force policy reduces wall load or preserves full-task reliability.",
        "recommended_next_direction_gate": "If approved, freeze a new paired contract that applies the same late load-transfer timing to both arms, leaves close/release at 50 N, compares fixed 50 N against bounded 35-50 N only in the guide-supported extraction segment, and restores the existing 235 N clamp only near actual guide exit. This changes load-transfer timing and must not be treated as a rerun or parameter tweak of R1.",
        "source_hashes": {
            "matrix": sha256(matrix_path),
            "protocol": sha256(protocol_path),
            "v7": sha256(ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"),
            "base": sha256(ROOT / "pick_place_ik.py"),
            "harness": sha256(ROOT / "tools/step_19_17_v10_adaptive_grip_diagnostic.py"),
        },
        "checks": [{"name": name, "passed": ok} for name, ok in checks],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R1_INTEGRATION_ANALYSIS: {'PASS' if passed else 'FAIL'} ({sum(ok for _, ok in checks)}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

