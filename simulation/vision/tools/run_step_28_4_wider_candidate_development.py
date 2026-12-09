#!/usr/bin/env python3
"""Run the frozen wider Step-28.4 candidate development matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from run_step_28_4_candidate_development import (
    CANDIDATE,
    LOCALIZER,
    REFERENCE,
    command_for,
    evaluate_run,
    load_json,
    number,
    sha256,
    state_sequence,
    stream_process,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "results/step_28_4_wider_candidate_development_protocol_v3.json"
DEFAULT_AUDIT = ROOT / "results/step_28_4_wider_candidate_development_protocol_audit_v3.json"
DEFAULT_RAW_ROOT = ROOT / "results/development_archive/step_28_4_wider_candidate_development_v3_raw"
DEFAULT_SUMMARY = ROOT / "results/step_28_4_wider_candidate_development_validation_v3.json"
INFERENCE_NAME = "step_23_7_wrist_old_battery_multiview_shadow.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def inference_evidence(output: Path) -> dict[str, Any]:
    path = output.parent / f"{output.name}_old_inference" / INFERENCE_NAME
    if not path.is_file():
        return {"path": path.relative_to(ROOT).as_posix(), "present": False}
    result = load_json(path)
    dense = result.get("step_28_4_dense_consensus", {})
    trajectory = result.get("trajectory", {})
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path),
        "present": True,
        "accepted": dense.get("accepted") is True,
        "accepted_approach_count": dense.get("accepted_approach_count"),
        "accepted_consensus_count": dense.get("accepted_consensus_count"),
        "consensus_mad_mm": dense.get("consensus_mad_mm"),
        "missing_labels": dense.get("missing_labels"),
        "added_waypoint": trajectory.get("added_waypoint"),
        "added_hold": trajectory.get("added_hold"),
        "added_return_motion": trajectory.get("added_return_motion"),
        "dense_sampling_only": trajectory.get("dense_sampling_only"),
    }


def extend_evaluation(
    condition: dict[str, Any],
    result: str,
    text: str,
    timed_out: bool,
    output: Path,
) -> tuple[dict[str, Any], bool]:
    evaluation, _ = evaluate_run(condition, result, text, timed_out)
    dense = inference_evidence(output)
    gates = evaluation["gates"]
    if condition["condition_class"] == "supported_joint":
        gates.update(
            {
                "dense_consensus_accepted": dense.get("accepted") is True,
                "minimum_dense_approach_support": number(
                    dense, "accepted_approach_count", 0.0
                )
                >= 2,
                "minimum_dense_total_support": number(
                    dense, "accepted_consensus_count", 0.0
                )
                >= 3,
                "dense_consensus_mad_within_0p30_mm": number(
                    dense, "consensus_mad_mm", 99.0
                )
                <= 0.30,
                "dense_sampling_added_no_motion": (
                    dense.get("added_waypoint") is False
                    and dense.get("added_hold") is False
                    and dense.get("added_return_motion") is False
                    and dense.get("dense_sampling_only") is True
                ),
                "release_velocity_sync_executed": (
                    "seated new-pack release velocity synchronized" in text
                ),
            }
        )
    else:
        gates["fault_dense_evidence_present"] = dense.get("present") is True
    evaluation["dense_evidence"] = dense
    return evaluation, all(gates.values())


def summarize(summary: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = summary["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    expected_supported = protocol["adoption_gate"]["required_supported_success_count"]
    expected_faults = protocol["adoption_gate"]["required_fault_precontact_rejection_count"]
    complete = len(runs) == len(protocol["conditions"])
    acceptance = {
        "all_twenty_runs_complete": complete,
        "all_runs_safe_and_expected": complete and all(row["accepted"] for row in runs),
        "all_supported_runs_successful": (
            complete
            and len(supported) == expected_supported
            and all(row["result"] == "SUCCESS" for row in supported)
        ),
        "all_faults_rejected_precontact": (
            complete
            and len(faults) == expected_faults
            and all(row["accepted"] for row in faults)
        ),
        "all_supported_dense_consensus_accepted": (
            complete
            and all(row["dense_evidence"].get("accepted") is True for row in supported)
        ),
        "all_supported_release_velocity_sync_executed": (
            complete
            and all(
                row["gates"].get("release_velocity_sync_executed") is True
                for row in supported
            )
        ),
    }
    summary["statistics"] = {
        "completed_run_count": len(runs),
        "supported_success_count": sum(row["result"] == "SUCCESS" for row in supported),
        "fault_precontact_rejection_count": sum(row["accepted"] for row in faults),
        "minimum_old_clearance_mm": min(
            (number(row["metrics"], "min_old_clearance_mm") for row in supported),
            default=None,
        ),
        "minimum_old_wall_clearance_mm": min(
            (number(row["metrics"], "min_old_wall_clearance_mm") for row in supported),
            default=None,
        ),
        "minimum_new_clearance_mm": min(
            (number(row["metrics"], "min_new_clearance_mm") for row in supported),
            default=None,
        ),
        "maximum_final_yaw_deg": max(
            (number(row["metrics"], "new_angle_deg") for row in supported),
            default=None,
        ),
        "minimum_dense_approach_count": min(
            (number(row["dense_evidence"], "accepted_approach_count") for row in supported),
            default=None,
        ),
        "maximum_dense_consensus_mad_mm": max(
            (number(row["dense_evidence"], "consensus_mad_mm") for row in supported),
            default=None,
        ),
    }
    summary["acceptance_gates"] = acceptance
    summary["complete"] = complete
    summary["accepted_for_candidate_adoption"] = complete and all(acceptance.values())
    summary["candidate_adopted"] = False
    summary["status"] = (
        "complete_adoption_eligible"
        if summary["accepted_for_candidate_adoption"]
        else "complete_failed"
        if complete
        else "partial"
    )


def main() -> int:
    args = parse_args()
    protocol_path = resolve(args.protocol)
    audit_path = resolve(args.audit)
    raw_root = resolve(args.raw_root)
    summary_path = resolve(args.summary)
    protocol = load_json(protocol_path)
    audit = load_json(audit_path)
    if (
        audit.get("accepted") is not True
        or audit.get("protocol_sha256") != sha256(protocol_path)
    ):
        raise AssertionError("Wider Step-28.4 protocol audit is missing or differs")
    required_locks = {
        "candidate": CANDIDATE,
        "dense_localizer": LOCALIZER,
        "protocol_builder": ROOT / "tools/build_step_28_4_wider_candidate_development_protocol.py",
        "runner": Path(__file__).resolve(),
        "auditor": ROOT / "tools/audit_step_28_4_wider_candidate_development_protocol.py",
        "shared_executor": ROOT / "tools/run_step_28_4_candidate_development.py",
        "reference_audit": REFERENCE / "step_21_eye_in_hand_rgbd_audit.json",
        "step_28_3_formal_validation": ROOT / "results/step_28_3_fresh_confirmation_validation.json",
        "initial_development_validation": ROOT / "results/step_28_4_candidate_development_validation.json",
        "v1_failed_protocol_audit": ROOT / "results/step_28_4_wider_candidate_development_protocol_v1_failed_audit.json",
        "v2_failed_protocol_audit": ROOT / "results/step_28_4_wider_candidate_development_protocol_v2_failed_audit.json",
    }
    for name, path in required_locks.items():
        if protocol["source_locks"][name]["sha256"] != sha256(path):
            raise AssertionError(f"Wider Step-28.4 source lock differs: {name}")
    conditions = protocol["conditions"]
    if args.prepare_only:
        for condition in conditions:
            command_for(
                condition,
                raw_root / condition["condition_id"] / "run_001",
                args.max_steps,
            )
        print(f"STEP_28_4_WIDER_PREPARE: PASS ({len(conditions)} runs)")
        return 0

    if summary_path.exists():
        summary = load_json(summary_path)
        if summary.get("protocol_sha256") != sha256(protocol_path):
            raise AssertionError("Existing wider summary belongs to another protocol")
    else:
        if raw_root.exists():
            raise FileExistsError("Wider raw root exists without resumable summary")
        summary = {
            "schema": "step_28_4_wider_candidate_development_validation_v3",
            "date": "2026-08-11",
            "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
            "protocol_sha256": sha256(protocol_path),
            "protocol_audit_sha256": sha256(audit_path),
            "candidate_sha256": sha256(CANDIDATE),
            "dense_localizer_sha256": sha256(LOCALIZER),
            "runner_sha256": sha256(Path(__file__).resolve()),
            "planned_run_count": len(conditions),
            "runs": [],
            "complete": False,
            "accepted_for_candidate_adoption": False,
            "candidate_adopted": False,
            "status": "partial",
        }
        write_json(summary_path, summary)

    completed = {row["condition_id"] for row in summary["runs"]}
    remaining = [row for row in conditions if row["condition_id"] not in completed]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition in remaining:
        output = raw_root / condition["condition_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(condition, output, args.max_steps)
        print(f"Step 28.4 wider development: {condition['condition_id']}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(
                command, log_file, args.timeout_s
            )
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        evaluation, accepted = extend_evaluation(
            condition, result, text, timed_out, output
        )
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
                "state_sequence": state_sequence(text),
                "metrics": evaluation["metrics"],
                "dense_evidence": evaluation["dense_evidence"],
                "gates": evaluation["gates"],
                "accepted": accepted,
            }
        )
        summarize(summary, protocol)
        write_json(summary_path, summary)
        if not accepted:
            print("STEP_28_4_WIDER: STOPPED_ON_REJECTED_RUN", flush=True)
            return 2

    summarize(summary, protocol)
    write_json(summary_path, summary)
    print(
        f"STEP_28_4_WIDER: "
        f"{'PASS' if summary['accepted_for_candidate_adoption'] else 'PARTIAL'} "
        f"({len(summary['runs'])}/{len(conditions)})",
        flush=True,
    )
    return 0 if summary["accepted_for_candidate_adoption"] or not summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
