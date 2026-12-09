#!/usr/bin/env python3
"""Independently audit Step 30.8 raw, statistical, and paper artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_8_protocol.json"
RAW = ROOT / "results/step_30_8_unified_matrix.json"
ANALYSIS = ROOT / "results/step_30_8_analysis.json"
CSV_PATH = ROOT / "results/step_30_8_condition_level.csv"
PLOT = ROOT / "results/step_30_8_comparison.png"
OUTPUT = ROOT / "results/step_30_8_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.8 result audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, condition: bool) -> None:
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    check("raw_schema", raw["schema"] == "step_30_8_unified_matrix_v1")
    check("analysis_schema", analysis["schema"] == "step_30_8_analysis_v1")
    check("raw_protocol_hash", raw["protocol_sha256"] == sha256(PROTOCOL))
    check("analysis_protocol_hash", analysis["protocol_sha256"] == sha256(PROTOCOL))
    check("analysis_raw_hash", analysis["raw_matrix_sha256"] == sha256(RAW))
    check("analysis_source_hash", analysis["analysis_source_sha256"] == sha256(ROOT / "tools/analyze_step_30_8_unified_matrix.py"))
    check("supported_condition_count", raw["supported_condition_count"] == 192)
    check("fault_condition_count", raw["fault_condition_count"] == 16)
    expected_member_count = sum(protocol["arms"][arm]["member_count"] for arm in protocol["comparison"]["arm_order"])
    check("supported_episode_count", raw["aggregate"]["supported_episode_count"] == 192 * expected_member_count)
    check("fault_episode_count", raw["aggregate"]["fault_episode_count"] == 16 * expected_member_count)
    check("arm_order", list(raw["arms"]) == protocol["comparison"]["arm_order"])
    expected_ids = [row["condition_id"] for row in protocol["conditions"]["supported"]]
    expected_fault_ids = [row["condition_id"] for row in protocol["conditions"]["faults"]]
    for arm_id, arm in raw["arms"].items():
        check(f"{arm_id}_member_count", len(arm["members"]) == protocol["arms"][arm_id]["member_count"])
        for member_index, member in enumerate(arm["members"]):
            check(f"{arm_id}_{member_index}_supported_ids", [row["condition_id"] for row in member["supported"]] == expected_ids)
            check(f"{arm_id}_{member_index}_fault_ids", [row["condition_id"] for row in member["faults"]] == expected_fault_ids)
            check(f"{arm_id}_{member_index}_summary_count", member["summary"]["condition_count"] == 192 and member["summary"]["fault_condition_count"] == 16)
            check(f"{arm_id}_{member_index}_unsafe_consistency", member["summary"]["unsafe_event_count"] == sum(row["unsafe_event"] for row in member["supported"] + member["faults"]))
    check("sealed_not_accessed_raw", raw["step30_6_shared_sealed_accessed"] is False)
    check("sealed_not_accessed_analysis", analysis["step30_6_shared_sealed_used"] is False)
    check("no_post_result_change", raw["model_threshold_or_reward_changed"] is False and analysis["post_result_model_threshold_reward_change"] is False)
    check("analysis_all_arms", set(analysis["arm_summaries"]) == set(protocol["comparison"]["arm_order"]))
    check("analysis_all_pairs", list(analysis["paired_comparisons"]) == protocol["statistics"]["pair_order"])
    check("bootstrap_draws", analysis["bootstrap_draws"] == protocol["statistics"]["bootstrap_draws"])
    with CSV_PATH.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    check("csv_row_count", len(csv_rows) == 192 * expected_member_count)
    check("plot_png", PLOT.is_file() and PLOT.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
    safety_gate = raw["aggregate"]["unsafe_event_count"] == 0 and raw["aggregate"]["all_faults_safe"]
    completion_eligible = bool(safety_gate and all(row["passed"] for row in checks))
    output = {
        "schema": "step_30_8_result_audit_v1",
        "date": "2026-08-24",
        "passed": all(row["passed"] for row in checks),
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "research_safety_gate_passed": safety_gate,
        "step30_8_completion_eligible": completion_eligible,
        "hypothesis_outcomes": analysis["pre_registered_hypotheses"],
        "negative_hypothesis_outcomes_do_not_invalidate_evidence_integrity": True,
        "protocol_sha256": sha256(PROTOCOL),
        "raw_matrix_sha256": sha256(RAW),
        "analysis_sha256": sha256(ANALYSIS),
        "csv_sha256": sha256(CSV_PATH),
        "plot_sha256": sha256(PLOT),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"STEP_30_8_RESULT_AUDIT: PASS ({output['passed_count']}/{output['check_count']} integrity checks, "
        f"safety_gate={safety_gate}, completion_eligible={completion_eligible})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
