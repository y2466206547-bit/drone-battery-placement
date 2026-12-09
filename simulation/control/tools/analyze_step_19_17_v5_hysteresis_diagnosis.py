#!/usr/bin/env python3
"""Read-only post-result diagnosis of Step19.17-v5 hysteresis behavior."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "results/step_19_17_v5_development_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v5_hysteresis_diagnosis.json"
PATTERN = re.compile(
    r"STEP19_17_V5_HYSTERETIC_UNLOAD: y_minus/y_plus_n=([0-9.]+)/([0-9.]+), "
    r"direction=([^,]+),.*below_exit_steps=(\d+)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v5 diagnosis")
    matrix = json.loads(MATRIX.read_text())
    candidate = [row for row in matrix["runs"] if row["physical_system"] == "step19_17_v5_candidate_r2"]
    run_diagnoses = []
    for row in candidate:
        log = ROOT / row["console_log"]
        text = log.read_text(errors="replace")
        observations = [
            {
                "y_minus_force_n": float(match.group(1)),
                "y_plus_force_n": float(match.group(2)),
                "label": match.group(3),
                "below_exit_steps": int(match.group(4)),
            }
            for match in PATTERN.finditer(text)
        ]
        labels = [item["label"] for item in observations]
        transitions = sum(left != right for left, right in zip(labels, labels[1:]))
        entries = sum(left == "hold_y" and right != "hold_y" for left, right in zip(labels, labels[1:]))
        releases = sum(left != "hold_y" and right == "hold_y" for left, right in zip(labels, labels[1:]))
        run_diagnoses.append({
            "case_id": row["case_id"],
            "arm": row["arm"],
            "result": row["result"],
            "success": row["result"] == "SUCCESS",
            "safe": row["safe"],
            "observation_count": len(observations),
            "maximum_logged_y_minus_force_n": max([item["y_minus_force_n"] for item in observations], default=0.0),
            "maximum_logged_y_plus_force_n": max([item["y_plus_force_n"] for item in observations], default=0.0),
            "hold_unload_transitions": transitions,
            "hold_to_unload_entries": entries,
            "unload_to_hold_releases": releases,
            "away_from_y_minus_observations": labels.count("away_from_y_minus"),
            "away_from_y_plus_observations": labels.count("away_from_y_plus"),
            "exit_counter_reached_seven": any(item["below_exit_steps"] == 7 for item in observations),
            "console_sha256_verified": sha256(log) == row["console_sha256"],
        })
    failures = [row for row in run_diagnoses if not row["success"]]
    successes = [row for row in run_diagnoses if row["success"]]
    checks = {
        "matrix_complete_negative": matrix["complete"] and matrix["status"] == "complete_negative",
        "candidate_rows_6": len(run_diagnoses) == 6,
        "candidate_success_3_failure_3": len(successes) == 3 and len(failures) == 3,
        "controller_logged_all_rows": all(row["observation_count"] > 0 for row in run_diagnoses),
        "hysteretic_release_sequence_observed_all_rows": all(row["exit_counter_reached_seven"] for row in run_diagnoses),
        "repeated_hold_unload_cycles_remain": all(row["hold_unload_transitions"] >= 4 for row in run_diagnoses),
        "only_y_plus_natural_contact_observed": all(row["away_from_y_minus_observations"] == 0 and row["away_from_y_plus_observations"] > 0 for row in run_diagnoses),
        "heavy_condition_failed_both_arms": sum("heavy_low_friction" in row["case_id"] and not row["success"] for row in run_diagnoses) == 2,
        "negative_condition_diverged_by_arm": sum("negative_y_hysteresis" in row["case_id"] and row["success"] for row in run_diagnoses) == 1 and sum("negative_y_hysteresis" in row["case_id"] and not row["success"] for row in run_diagnoses) == 1,
        "console_hashes_verified": all(row["console_sha256_verified"] for row in run_diagnoses),
    }
    passed = all(checks.values())
    result = {
        "schema": "step_19_17_v5_hysteresis_diagnosis_v1",
        "date": "2026-08-25",
        "scope": "read-only diagnosis after immutable 9/9 completion",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "checks": checks,
        "runs": run_diagnoses,
        "observed_failure_wall_force_n": [15.60, 9.01, 9.41],
        "interpretation": {
            "supported": [
                "v5 converted one-step threshold chatter into delayed eight-step unload latches",
                "delayed latches still repeated and did not prevent unsafe side contact in three of six candidate rows",
                "the heavy low-friction failure in both arms rules out a learned-arm-only explanation",
                "natural Isaac contact still exercised only the y-plus channel",
            ],
            "inference_not_causal_proof": "The fixed 0.50 mm carried-pose-relative reference plus full-guide 0.04 mm/step response may accumulate an excessive correction; a future design must measure command-response and bound total displacement or use force-proportional admittance before another matrix.",
            "not_supported": [
                "adopting v5",
                "claiming both physical force signs were validated",
                "attributing the negative-condition learned failure solely to RL",
                "relaxing the unchanged 5 N wall-force safety threshold",
            ],
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V5_HYSTERESIS_DIAGNOSIS: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
