#!/usr/bin/env python3
"""Execute one end-to-end Step-28.4 terminal-anchor fallback regression."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time

from run_step_28_4_terminal_anchor_wider_adoption import (
    ROOT,
    command_for,
    evaluate_run,
    load_json,
    number,
    sha256,
    state_sequence,
    stream_process,
    write_json,
)


PROTOCOL = ROOT / "results/step_28_4_terminal_anchor_fallback_regression_protocol.json"
AUDIT = ROOT / "results/step_28_4_terminal_anchor_fallback_regression_protocol_audit.json"
RAW_ROOT = (
    ROOT
    / "results/development_archive/step_28_4_terminal_anchor_fallback_regression_raw"
)
SUMMARY = ROOT / "results/step_28_4_terminal_anchor_fallback_regression_validation.json"


def main() -> int:
    if SUMMARY.exists() or RAW_ROOT.exists():
        raise FileExistsError("Fallback regression output already exists")
    protocol = load_json(PROTOCOL)
    audit = load_json(AUDIT)
    if audit.get("accepted") is not True or audit.get("protocol_sha256") != sha256(
        PROTOCOL
    ):
        raise AssertionError("Fallback regression protocol audit differs")
    for name, record in protocol["source_locks"].items():
        path = ROOT / record["path"]
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise AssertionError(f"Fallback regression source lock differs: {name}")

    condition = protocol["condition"]
    output = RAW_ROOT / condition["condition_id"] / "run_001"
    output.mkdir(parents=True, exist_ok=False)
    command = command_for(condition, output, 40000)
    print("Step 28.4 fallback branch end-to-end regression", flush=True)
    started = time.monotonic()
    with (output / "run.log").open("w", encoding="utf-8") as log_file:
        return_code, timed_out, text = stream_process(command, log_file, 300)
    result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
    result = result_lines[-1] if result_lines else "MISSING"
    evaluation, base_accepted = evaluate_run(
        condition, result, text, timed_out, output
    )
    evidence = evaluation["terminal_anchor_evidence"]
    branch_gates = {
        "base_supported_run_gates": base_accepted,
        "existing_final_route_0250_anchor_executed": evidence.get(
            "quality_anchor_source"
        )
        == "existing_final_route_0250",
        "terminal_pregrasp_quality_failed": evidence.get(
            "stable_pregrasp_quality_accepted"
        )
        is False,
        "final_route_0250_quality_passed": evidence.get(
            "final_route_0250_quality_accepted"
        )
        is True,
        "independent_late_support_present": number(
            evidence, "independent_late_support_count", 0.0
        )
        >= 1.0,
        "minimum_two_view_consensus": number(
            evidence, "accepted_consensus_count", 0.0
        )
        >= 2.0,
        "consensus_mad_within_0p30_mm": number(
            evidence, "consensus_mad_mm", 99.0
        )
        <= 0.30,
        "fused_raw_y_within_0p50_mm": abs(
            number(evidence, "fused_raw_y_mm", 99.0)
        )
        <= 0.50,
    }
    accepted = all(branch_gates.values())
    summary = {
        "schema": "step_28_4_terminal_anchor_fallback_regression_validation_v1",
        "date": "2026-08-11",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "protocol_audit_sha256": sha256(AUDIT),
        "condition_id": condition["condition_id"],
        "historical_source_condition_id": condition[
            "historical_source_condition_id"
        ],
        "excluded_from_targeted_and_wider_statistical_denominators": True,
        "command": command,
        "output_directory": output.relative_to(ROOT).as_posix(),
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 3),
        "result": result,
        "state_sequence": state_sequence(text),
        "metrics": evaluation["metrics"],
        "terminal_anchor_evidence": evidence,
        "base_gates": evaluation["gates"],
        "branch_gates": branch_gates,
        "accepted": accepted,
        "candidate_adopted": False,
        "step_28_4_complete": False,
    }
    write_json(SUMMARY, summary)
    print(
        "STEP_28_4_TERMINAL_ANCHOR_FALLBACK: "
        f"{'PASS' if accepted else 'FAIL'}",
        flush=True,
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
