#!/usr/bin/env python3
"""Post-hoc read-only audit of the frozen Step19.17-v8 negative conclusion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"
MATRIX = ROOT / "results/step_19_17_v8_bias_pair_matrix.json"
PREREGISTERED_ANALYSIS = ROOT / "results/step_19_17_v8_bias_pair_analysis.json"
OUTPUT = ROOT / "results/step_19_17_v8_negative_conclusion_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v8 negative-conclusion audit")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    preregistered = json.loads(PREREGISTERED_ANALYSIS.read_text())
    rows = matrix["runs"]
    original = [row for row in rows if row["bias_arm"] == "original_bias"]
    neutral = [row for row in rows if row["bias_arm"] == "neutral_bias"]
    texts = {row["case_id"]: (ROOT / row["console_log"]).read_text(errors="replace") for row in rows}
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("protocol_hash", matrix["protocol_sha256"] == sha256(PROTOCOL))
    check("complete_frozen_6", matrix["complete"] is True and len(rows) == 6)
    check("preregistered_adoption_rejected", preregistered["passed"] is False and preregistered["decision"]["neutral_bias_adopted_for_development"] is False)
    check("console_hashes", all(sha256(ROOT / row["console_log"]) == row["console_sha256"] for row in rows))
    check("v7_configuration_loaded_6", all("STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in texts[row["case_id"]] for row in rows))
    check("original_bias_runtime_3", len(original) == 3 and all("mechanical_Y_bias_mm=-3.0000, mechanical_roll_bias_deg=-0.450" in texts[row["case_id"]] for row in original))
    check("neutral_bias_runtime_3", len(neutral) == 3 and all("mechanical_Y_bias_mm=0.0000, mechanical_roll_bias_deg=0.000" in texts[row["case_id"]] for row in neutral))
    check("neutral_wrapper_marker_isolated", len(neutral) == 3 and all("STEP19_17_V8_NEUTRAL_GRASP_BIAS:" in texts[row["case_id"]] for row in neutral) and all("STEP19_17_V8_NEUTRAL_GRASP_BIAS:" not in texts[row["case_id"]] for row in original))
    check("neutral_guide_crossing_3", len(neutral) == 3 and all("Old battery geometrically crossed the guide boundary during contact closing" in row["result"] for row in neutral))
    check("neutral_extract_not_reached_3", len(neutral) == 3 and all(not row["causal_metrics"]["extract_old_reached"] for row in neutral))
    check("original_extract_reached_3", len(original) == 3 and all(row["causal_metrics"]["extract_old_reached"] for row in original))
    check("original_extraction_completed_2", sum(row["causal_metrics"]["old_extraction_completed"] for row in original) == 2)
    check("original_full_success_1", sum(row["result"] == "SUCCESS" for row in original) == 1)
    check("neutral_full_success_0", sum(row["result"] == "SUCCESS" for row in neutral) == 0)
    check("no_completed_row_rerun", len({row["case_id"] for row in rows}) == 6)
    passed = all(bool(row["passed"]) for row in checks)
    payload = {
        "schema": "step_19_17_v8_negative_conclusion_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "purpose": "Correct the marker semantics without changing the preregistered adoption analysis or any simulation row.",
        "correction": {
            "preregistered_marker": "STEP19_17_V7_ENTRY_ANCHOR_CONTROL is emitted only after extract_old starts",
            "correct_loaded_marker": "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL is emitted at startup",
            "effect_on_adoption_decision": "none",
        },
        "negative_conclusion": {
            "neutral_combined_bias_rejected": passed,
            "reason": "All three neutral rows crossed the guide boundary during physical contact closing before extraction, while all three original rows reached extraction and two completed old-battery extraction.",
            "individual_y_vs_roll_attribution_available": False,
            "same_conditions_rerun_or_retune_allowed": False,
        },
        "source_hashes": {
            "protocol": sha256(PROTOCOL),
            "matrix": sha256(MATRIX),
            "preregistered_analysis": sha256(PREREGISTERED_ANALYSIS),
        },
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V8_NEGATIVE_CONCLUSION_AUDIT: "
        f"{'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
