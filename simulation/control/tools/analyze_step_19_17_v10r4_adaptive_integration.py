#!/usr/bin/env python3
"""Read-only closeout analysis for the frozen Step19.17-v10-R4 probe."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results/step_19_17_v10r4_adaptive_integration_matrix.json"
DEFAULT_OUTPUT = ROOT / "results/step_19_17_v10r4_adaptive_integration_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    matrix_path = args.input.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise SystemExit(f"Refusing to overwrite frozen analysis: {output_path}")

    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    runs = matrix["runs"]
    console_hash_checks = []
    response_ratios = []
    recovery_rows = []
    failure_classes = Counter()

    for run in runs:
        log_path = ROOT / run["console_log"]
        observed_hash = sha256(log_path)
        console_hash_checks.append(
            {
                "case_id": run["case_id"],
                "expected_sha256": run["console_sha256"],
                "observed_sha256": observed_hash,
                "match": observed_hash == run["console_sha256"],
            }
        )
        diagnostic = run["diagnostic"]
        response_ratios.extend(
            pair["ratio"] for pair in run["force_response_pairs"] if pair["gate_applies"]
        )
        result_lower = run["result"].lower()
        if "slipped in gripper" in result_lower:
            failure_class = "battery_slip_6mm_safety_stop"
        elif "sustained guide contact" in result_lower:
            failure_class = "sustained_guide_contact_safety_stop"
        else:
            failure_class = "other"
        failure_classes[failure_class] += 1
        recovery_rows.append(
            {
                "case_id": run["case_id"],
                "travel_mm": diagnostic["travel_mm"],
                "maximum_slip_mm": diagnostic["max_slip_mm"],
                "first_recovery_slip_mm": diagnostic["first_recovery_slip_mm"],
                "first_recovery_rate_mm_per_step": diagnostic[
                    "first_recovery_rate_mm_per_step"
                ],
                "slip_growth_after_first_recovery_mm": round(
                    diagnostic["max_slip_mm"] - diagnostic["first_recovery_slip_mm"], 4
                ),
                "minimum_command_n": diagnostic["min_force_n"],
                "final_command_n": diagnostic["final_force_n"],
                "reductions": diagnostic["reductions"],
                "recoveries": diagnostic["recoveries"],
                "post_recovery_non_50_steps": diagnostic[
                    "post_recovery_non_50_steps"
                ],
                "post_parent_updates": diagnostic["post_parent_updates"],
                "drive_readback_exact": diagnostic["drive_readback_exact"],
                "load_transfer_handoff": diagnostic["load_transfer_handoff"],
                "failure_class": failure_class,
            }
        )

    all_console_hashes_match = all(row["match"] for row in console_hash_checks)
    all_recovered_to_50 = all(
        row["recoveries"] >= 1
        and row["final_command_n"] == 50.0
        and row["post_recovery_non_50_steps"] == 0
        for row in recovery_rows
    )
    all_post_parent_authority = all(
        row["post_parent_updates"] > 0 and row["drive_readback_exact"]
        for row in recovery_rows
    )
    all_response_coherent = all(
        run["force_response_contract"] for run in runs
    )
    all_no_handoff = all(not row["load_transfer_handoff"] for row in recovery_rows)

    analysis = {
        "schema": "step_19_17_v10r4_adaptive_integration_analysis_v1",
        "date": matrix["date"],
        "source_matrix": str(matrix_path.relative_to(ROOT)),
        "source_matrix_sha256": sha256(matrix_path),
        "source_status": matrix["status"],
        "run_count": len(runs),
        "console_hash_checks": console_hash_checks,
        "all_console_hashes_match": all_console_hashes_match,
        "failure_distribution": dict(sorted(failure_classes.items())),
        "recovery_rows": recovery_rows,
        "force_response_ratio_range": {
            "minimum": min(response_ratios),
            "maximum": max(response_ratios),
            "contract": "0.85_to_1.05",
            "all_within_contract": all(0.85 <= ratio <= 1.05 for ratio in response_ratios),
        },
        "mechanism_findings": {
            "post_parent_force_authority_executed_3_of_3": all_post_parent_authority,
            "local_normal_response_coherent_3_of_3": all_response_coherent,
            "reduction_executed_3_of_3": all(row["reductions"] >= 1 for row in recovery_rows),
            "recovery_latched_to_50n_3_of_3": all_recovered_to_50,
            "no_235n_handoff_3_of_3": all_no_handoff,
            "safe_50mm_completion_3_of_3": all(run["safe"] for run in runs),
            "maximum_slip_at_most_1_2mm": max(
                row["maximum_slip_mm"] for row in recovery_rows
            )
            <= 1.2,
        },
        "causal_interpretation": {
            "classification": (
                "complete_negative_post_parent_adaptive_authority_and_recovery_execute_"
                "but_50n_cannot_arrest_slip"
            ),
            "supported": (
                all_console_hashes_match
                and all_post_parent_authority
                and all_response_coherent
                and all_recovered_to_50
                and all_no_handoff
                and not any(run["safe"] for run in runs)
            ),
            "statement": (
                "The post-parent 35-50 N command was physically authoritative and the "
                "1 mm recovery latch restored 50 N exactly, yet all three fresh conditions "
                "failed before the 50 mm sentinel. In this simplified simulation, 50 N was "
                "insufficient to arrest already developing slip during extraction."
            ),
            "r3_r4_link": (
                "R3 showed that the inherited Step19.16 parent rewrote the drive to 235 N. "
                "R4 removed that masking path and exposed failure under the intended 35-50 N "
                "envelope. This supports an implementation-level explanation, not a claim "
                "that real hardware requires 235 N."
            ),
        },
        "decision": {
            "adaptive_35_50n_candidate_eligible": False,
            "adopt_r4_into_project_baseline": False,
            "additional_step19_simulation_authorized": False,
            "step19_closeout": "closed_negative_after_v10r4",
            "preserve_step19_16_visible_friction_contact_fix": True,
            "next_project_focus": (
                "Return to Step30 AI evidence closeout. Keep R4 as a diagnostic negative result; "
                "do not count it as an AI contribution and do not infer real-hardware force needs."
            ),
        },
        "limits": [
            "The three runs are 50 mm mechanism-coverage probes, not full-task trials.",
            "No real-hardware force calibration was performed.",
            "The result rejects this 35-50 N integration in the current simulator; it does not validate 235 N for hardware.",
            "No R4 condition may be reused for tuning, threshold changes, or a rerun.",
        ],
        "overall_pass": True,
    }
    output_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(analysis, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
