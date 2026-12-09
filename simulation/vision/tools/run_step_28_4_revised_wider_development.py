#!/usr/bin/env python3
"""Run the frozen revised wider Step-28.4 candidate-v2 matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time
from typing import Any

import run_step_28_4_candidate_development as shared
from run_step_28_4_wider_candidate_development import (
    extend_evaluation,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "steps/experiments/step_28_4_reliability_candidate_v2.py"
DENSE_LOCALIZER = ROOT / "tools/step_28_4_wrist_old_battery_dense_consensus_v2.py"
PROTOCOL = ROOT / "results/step_28_4_revised_wider_development_protocol.json"
AUDIT = ROOT / "results/step_28_4_revised_wider_development_protocol_audit.json"
RAW_ROOT = ROOT / "results/development_archive/step_28_4_revised_wider_development_raw"
SUMMARY = ROOT / "results/step_28_4_revised_wider_development_validation.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def command_for(condition: dict[str, Any], output: Path, max_steps: int) -> list[str]:
    original_candidate = shared.CANDIDATE
    shared.CANDIDATE = CANDIDATE
    try:
        return shared.command_for(condition, output, max_steps)
    finally:
        shared.CANDIDATE = original_candidate


def main() -> int:
    args = parse_args()
    protocol = shared.load_json(PROTOCOL)
    audit = shared.load_json(AUDIT)
    if audit.get("accepted") is not True or audit.get("protocol_sha256") != shared.sha256(PROTOCOL):
        raise AssertionError("Revised wider protocol audit is missing or differs")
    required_locks = {
        "candidate_v2": CANDIDATE,
        "base_candidate_v1": ROOT / "steps/experiments/step_28_4_reliability_candidate.py",
        "dense_localizer_v2": DENSE_LOCALIZER,
        "dense_localizer_v1": ROOT / "tools/step_28_4_wrist_old_battery_dense_consensus.py",
        "protocol_builder": ROOT / "tools/build_step_28_4_revised_wider_development_protocol.py",
        "runner": Path(__file__).resolve(),
        "auditor": ROOT / "tools/audit_step_28_4_revised_wider_development_protocol.py",
        "shared_executor": ROOT / "tools/run_step_28_4_candidate_development.py",
        "wider_evaluation_helper": ROOT / "tools/run_step_28_4_wider_candidate_development.py",
        "reference_audit": shared.REFERENCE / "step_21_eye_in_hand_rgbd_audit.json",
        "step_28_3_formal_validation": ROOT / "results/step_28_3_fresh_confirmation_validation.json",
        "initial_development_validation": ROOT / "results/step_28_4_candidate_development_validation.json",
        "failed_wider_v3_validation": ROOT / "results/step_28_4_wider_candidate_development_validation_v3.json",
    }
    for name, path in required_locks.items():
        if protocol["source_locks"][name]["sha256"] != shared.sha256(path):
            raise AssertionError(f"Revised wider source lock differs: {name}")
    conditions = protocol["conditions"]
    if args.prepare_only:
        for condition in conditions:
            command_for(condition, RAW_ROOT / condition["condition_id"] / "run_001", args.max_steps)
        print("STEP_28_4_REVISED_WIDER_PREPARE: PASS (20 runs)")
        return 0

    if SUMMARY.exists():
        summary = shared.load_json(SUMMARY)
        if summary.get("protocol_sha256") != shared.sha256(PROTOCOL):
            raise AssertionError("Existing revised wider summary belongs to another protocol")
    else:
        if RAW_ROOT.exists():
            raise FileExistsError("Revised wider raw root exists without resumable summary")
        summary = {
            "schema": "step_28_4_revised_wider_development_validation_v1",
            "date": "2026-08-11",
            "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
            "protocol_sha256": shared.sha256(PROTOCOL),
            "protocol_audit_sha256": shared.sha256(AUDIT),
            "candidate_v2_sha256": shared.sha256(CANDIDATE),
            "base_candidate_v1_sha256": shared.sha256(required_locks["base_candidate_v1"]),
            "dense_localizer_v2_sha256": shared.sha256(DENSE_LOCALIZER),
            "runner_sha256": shared.sha256(Path(__file__).resolve()),
            "planned_run_count": len(conditions),
            "runs": [],
            "complete": False,
            "accepted_for_candidate_adoption": False,
            "candidate_adopted": False,
            "status": "partial",
        }
        shared.write_json(SUMMARY, summary)
    completed = {row["condition_id"] for row in summary["runs"]}
    remaining = [row for row in conditions if row["condition_id"] not in completed]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition in remaining:
        output = RAW_ROOT / condition["condition_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(condition, output, args.max_steps)
        print(f"Step 28.4 revised wider: {condition['condition_id']}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = shared.stream_process(command, log_file, args.timeout_s)
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        evaluation, accepted = extend_evaluation(condition, result, text, timed_out, output)
        summary["runs"].append(
            {
                "status": "complete",
                "condition_id": condition["condition_id"],
                "condition_class": condition["condition_class"],
                "run_seed": condition["run_seed"],
                "arguments": condition["arguments"],
                "output_directory": output.relative_to(ROOT).as_posix(),
                "command": command,
                "return_code": return_code,
                "timed_out": timed_out,
                "elapsed_s": round(time.monotonic() - started, 3),
                "result": result,
                "state_sequence": shared.state_sequence(text),
                "metrics": evaluation["metrics"],
                "dense_evidence": evaluation["dense_evidence"],
                "gates": evaluation["gates"],
                "accepted": accepted,
            }
        )
        summarize(summary, protocol)
        shared.write_json(SUMMARY, summary)
        if not accepted:
            print("STEP_28_4_REVISED_WIDER: STOPPED_ON_REJECTED_RUN", flush=True)
            return 2
    summarize(summary, protocol)
    shared.write_json(SUMMARY, summary)
    print(
        f"STEP_28_4_REVISED_WIDER: "
        f"{'PASS' if summary['accepted_for_candidate_adoption'] else 'PARTIAL'} "
        f"({len(summary['runs'])}/{len(conditions)})",
        flush=True,
    )
    return 0 if summary["accepted_for_candidate_adoption"] or not summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
