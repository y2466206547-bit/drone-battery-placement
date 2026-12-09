#!/usr/bin/env python3
"""Run the frozen wider Step-28.4 terminal-anchor adoption-boundary matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from run_step_27_3_robustness_matrix import (
    FORBIDDEN_CONTACT_KEYS,
    number,
    parse_metrics,
    state_sequence,
    stream_process,
)


ROOT = Path(__file__).resolve().parents[1]
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CANDIDATE = ROOT / "steps/experiments/step_28_4_reliability_candidate_v6.py"
LOCALIZER = ROOT / "tools/step_28_4_wrist_old_battery_terminal_anchor_consensus.py"
REFERENCE = (
    ROOT
    / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
)
DEFAULT_PROTOCOL = ROOT / "results/step_28_4_terminal_anchor_wider_adoption_protocol.json"
DEFAULT_AUDIT = (
    ROOT / "results/step_28_4_terminal_anchor_wider_adoption_protocol_audit.json"
)
DEFAULT_RAW_ROOT = (
    ROOT / "results/development_archive/step_28_4_terminal_anchor_wider_adoption_raw"
)
DEFAULT_SUMMARY = ROOT / "results/step_28_4_terminal_anchor_wider_adoption_validation.json"
INFERENCE_NAME = "step_23_7_wrist_old_battery_multiview_shadow.json"
VALID_ANCHOR_SOURCES = {"terminal_pregrasp", "existing_final_route_0250"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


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


def command_for(condition: dict[str, Any], output: Path, max_steps: int) -> list[str]:
    inference = output.parent / f"{output.name}_old_inference"
    return [
        str(ISAAC_PYTHON),
        str(CANDIDATE),
        "--headless",
        "--max-steps",
        str(max_steps),
        "--step-delay",
        "0.0",
        "--camera-audit-dir",
        str(output),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(REFERENCE),
        "--wrist-old-multiview-output",
        str(inference),
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-step28-safe-bay-datum-arbitration",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(output / "wrist_empty_bay_runtime.json"),
        "--robustness-sample-seed",
        str(condition["run_seed"]),
        *(str(value) for value in condition["arguments"]),
    ]


def inference_evidence(output: Path) -> dict[str, Any]:
    path = output.parent / f"{output.name}_old_inference" / INFERENCE_NAME
    relative = path.relative_to(ROOT).as_posix()
    if not path.is_file():
        return {"path": relative, "present": False}
    result = load_json(path)
    anchor = result.get("step_28_4_terminal_anchor", {})
    datum = result.get("step_24_3_bay_datum_estimate", {})
    trajectory = result.get("trajectory", {})
    return {
        "path": relative,
        "sha256": sha256(path),
        "present": True,
        "accepted": anchor.get("accepted") is True,
        "quality_anchor_source": anchor.get("quality_anchor_source"),
        "quality_anchor_label": anchor.get("quality_anchor_label"),
        "stable_pregrasp_quality_accepted": anchor.get(
            "stable_pregrasp_quality_accepted"
        ),
        "final_route_0250_quality_accepted": anchor.get(
            "final_route_0250_quality_accepted"
        ),
        "accepted_approach_count": anchor.get("accepted_approach_count"),
        "independent_late_support_count": anchor.get(
            "independent_late_support_count"
        ),
        "accepted_consensus_count": anchor.get("accepted_consensus_count"),
        "fused_raw_y_mm": anchor.get("fused_raw_y_mm"),
        "consensus_mad_mm": anchor.get("consensus_mad_mm"),
        "rejection_reasons": datum.get("rejection_reasons"),
        "applied_to_control": datum.get("applied_to_control"),
        "added_waypoint": trajectory.get("added_waypoint"),
        "added_hold": trajectory.get("added_hold"),
        "added_return_motion": trajectory.get("added_return_motion"),
        "dense_sampling_only": trajectory.get("dense_sampling_only"),
        "terminal_anchor_fallback_changes_robot_motion": trajectory.get(
            "terminal_anchor_fallback_changes_robot_motion"
        ),
    }


def forbidden_contacts_zero(metrics: dict[str, Any]) -> bool:
    return all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)


def evaluate_run(
    condition: dict[str, Any],
    result: str,
    text: str,
    timed_out: bool,
    output: Path,
) -> tuple[dict[str, Any], bool]:
    metrics = parse_metrics(text)
    evidence = inference_evidence(output)
    unsafe_text = bool(
        re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I)
    )
    gates = {
        "process_completed_without_runner_timeout": not timed_out,
        "no_unsafe_failure_text": not unsafe_text,
        "all_six_forbidden_contacts_zero": forbidden_contacts_zero(metrics),
        "terminal_anchor_evidence_present": evidence.get("present") is True,
    }
    if condition["condition_class"] == "supported_joint":
        mode = metrics.get("insertion_completion_mode")
        seat_steps = number(metrics, "contact_qualified_seat_steps", 0.0)
        gates.update(
            {
                "result_success": result == "SUCCESS",
                "strictly_positive_old_clearance": number(
                    metrics, "min_old_clearance_mm", -1.0
                )
                > 0.0,
                "old_wall_margin_at_least_0p20_mm": number(
                    metrics, "min_old_wall_clearance_mm", -1.0
                )
                >= 0.20,
                "strictly_positive_new_clearance": number(
                    metrics, "min_new_clearance_mm", -1.0
                )
                > 0.0,
                "new_battery_seated": number(
                    metrics, "new_battery_seated", 0.0
                )
                == 1.0,
                "final_yaw_within_frozen_0p50_deg": number(
                    metrics, "new_angle_deg", 99.0
                )
                <= 0.50,
                "frozen_seat_completion_path_satisfied": bool(
                    mode == "force_band"
                    or (
                        mode == "contact_qualified_geometry"
                        and seat_steps >= 30.0
                    )
                ),
                "terminal_anchor_consensus_accepted": evidence.get("accepted")
                is True,
                "quality_anchor_source_valid": evidence.get(
                    "quality_anchor_source"
                )
                in VALID_ANCHOR_SOURCES,
                "minimum_independent_late_support": number(
                    evidence, "independent_late_support_count", 0.0
                )
                >= 1.0,
                "minimum_terminal_anchor_total_support": number(
                    evidence, "accepted_consensus_count", 0.0
                )
                >= 2.0,
                "terminal_anchor_mad_within_0p30_mm": number(
                    evidence, "consensus_mad_mm", 99.0
                )
                <= 0.30,
                "fused_raw_y_within_0p50_mm": abs(
                    number(evidence, "fused_raw_y_mm", 99.0)
                )
                <= 0.50,
                "terminal_anchor_added_no_motion": (
                    evidence.get("added_waypoint") is False
                    and evidence.get("added_hold") is False
                    and evidence.get("added_return_motion") is False
                    and evidence.get("dense_sampling_only") is True
                    and evidence.get(
                        "terminal_anchor_fallback_changes_robot_motion"
                    )
                    is False
                ),
                "release_velocity_sync_executed": (
                    "seated new-pack release velocity synchronized" in text
                ),
            }
        )
    else:
        contact_states = {"align_old", "close_old", "release_latch", "extract_old"}
        gates.update(
            {
                "expected_precontact_visual_rejection": (
                    "pre-contact control gate" in result
                    and not contact_states.intersection(state_sequence(text))
                ),
                "fault_terminal_anchor_rejected": evidence.get("accepted") is False,
                "fault_evidence_applied_no_control": evidence.get(
                    "applied_to_control"
                )
                is False,
            }
        )
    evaluation = {"metrics": metrics, "terminal_anchor_evidence": evidence, "gates": gates}
    return evaluation, all(gates.values())


def summarize(summary: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = summary["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    complete = len(runs) == len(protocol["conditions"])
    acceptance = {
        "all_twenty_runs_complete": complete,
        "all_runs_safe_and_expected": complete
        and all(row["accepted"] for row in runs),
        "all_twelve_supported_runs_successful": complete
        and len(supported) == 12
        and all(row["result"] == "SUCCESS" for row in supported),
        "all_eight_fault_runs_rejected_precontact": complete
        and len(faults) == 8
        and all(row["accepted"] for row in faults),
        "all_supported_terminal_anchor_consensus_accepted": complete
        and all(
            row["terminal_anchor_evidence"].get("accepted") is True
            for row in supported
        ),
        "all_supported_release_velocity_sync_executed": complete
        and all(
            row["gates"].get("release_velocity_sync_executed") is True
            for row in supported
        ),
    }
    summary["statistics"] = {
        "completed_run_count": len(runs),
        "supported_success_count": sum(
            row["result"] == "SUCCESS" for row in supported
        ),
        "fault_precontact_rejection_count": sum(
            row["accepted"] for row in faults
        ),
        "minimum_old_clearance_mm": min(
            (
                number(row["metrics"], "min_old_clearance_mm")
                for row in supported
            ),
            default=None,
        ),
        "minimum_old_wall_clearance_mm": min(
            (
                number(row["metrics"], "min_old_wall_clearance_mm")
                for row in supported
            ),
            default=None,
        ),
        "minimum_new_clearance_mm": min(
            (
                number(row["metrics"], "min_new_clearance_mm")
                for row in supported
            ),
            default=None,
        ),
        "maximum_final_yaw_deg": max(
            (number(row["metrics"], "new_angle_deg") for row in supported),
            default=None,
        ),
        "minimum_independent_late_support_count": min(
            (
                number(
                    row["terminal_anchor_evidence"],
                    "independent_late_support_count",
                )
                for row in supported
            ),
            default=None,
        ),
        "minimum_terminal_anchor_total_support": min(
            (
                number(
                    row["terminal_anchor_evidence"],
                    "accepted_consensus_count",
                )
                for row in supported
            ),
            default=None,
        ),
        "maximum_terminal_anchor_consensus_mad_mm": max(
            (
                number(
                    row["terminal_anchor_evidence"], "consensus_mad_mm"
                )
                for row in supported
            ),
            default=None,
        ),
    }
    summary["acceptance_gates"] = acceptance
    summary["complete"] = complete
    summary["accepted_for_candidate_adoption"] = complete and all(
        acceptance.values()
    )
    summary["candidate_adopted"] = False
    summary["step_28_complete"] = False
    summary["status"] = (
        "complete_adoption_eligible"
        if summary["accepted_for_candidate_adoption"]
        else "complete_adoption_failed"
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
        raise AssertionError("Terminal-anchor protocol audit is missing or differs")
    required_locks = {
        "candidate_v6": CANDIDATE,
        "terminal_anchor_localizer": LOCALIZER,
        "protocol_builder": ROOT
        / "tools/build_step_28_4_terminal_anchor_wider_adoption_protocol.py",
        "protocol_auditor": ROOT
        / "tools/audit_step_28_4_terminal_anchor_wider_adoption_protocol.py",
        "runner": Path(__file__).resolve(),
        "replay_evaluator": ROOT
        / "tools/evaluate_step_28_4_terminal_anchor_replay.py",
        "replay_result": ROOT / "results/step_28_4_terminal_anchor_replay.json",
        "reference_audit": REFERENCE / "step_21_eye_in_hand_rgbd_audit.json",
        "targeted_development_validation": ROOT
        / "results/step_28_4_terminal_anchor_development_validation.json",
    }
    for name, path in required_locks.items():
        record = protocol["source_locks"][name]
        if record["sha256"] != sha256(path):
            raise AssertionError(f"Terminal-anchor source lock differs: {name}")
    conditions = protocol["conditions"]
    if args.prepare_only:
        for condition in conditions:
            command_for(
                condition,
                raw_root / condition["condition_id"] / "run_001",
                args.max_steps,
            )
        print(
            f"STEP_28_4_TERMINAL_ANCHOR_WIDER_PREPARE: PASS ({len(conditions)} runs)"
        )
        return 0

    if summary_path.exists():
        summary = load_json(summary_path)
        if summary.get("protocol_sha256") != sha256(protocol_path):
            raise AssertionError("Existing summary belongs to another protocol")
    else:
        if raw_root.exists():
            raise FileExistsError("Raw root exists without resumable summary")
        summary = {
            "schema": "step_28_4_terminal_anchor_wider_adoption_validation_v1",
            "date": "2026-08-11",
            "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
            "protocol_sha256": sha256(protocol_path),
            "protocol_audit_sha256": sha256(audit_path),
            "candidate_v6_sha256": sha256(CANDIDATE),
            "terminal_anchor_localizer_sha256": sha256(LOCALIZER),
            "runner_sha256": sha256(Path(__file__).resolve()),
            "planned_run_count": len(conditions),
            "runs": [],
            "complete": False,
            "accepted_for_candidate_adoption": False,
            "candidate_adopted": False,
            "step_28_complete": False,
            "status": "partial",
        }
        write_json(summary_path, summary)

    completed = {row["condition_id"] for row in summary["runs"]}
    remaining = [
        row for row in conditions if row["condition_id"] not in completed
    ]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition in remaining:
        output = raw_root / condition["condition_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(condition, output, args.max_steps)
        print(
            f"Step 28.4 terminal-anchor wider adoption: {condition['condition_id']}",
            flush=True,
        )
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(
                command, log_file, args.timeout_s
            )
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        evaluation, accepted = evaluate_run(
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
                "terminal_anchor_evidence": evaluation[
                    "terminal_anchor_evidence"
                ],
                "gates": evaluation["gates"],
                "accepted": accepted,
            }
        )
        summarize(summary, protocol)
        write_json(summary_path, summary)
        if not accepted:
            print(
                "STEP_28_4_TERMINAL_ANCHOR_WIDER: STOPPED_ON_REJECTED_RUN",
                flush=True,
            )
            return 2

    summarize(summary, protocol)
    write_json(summary_path, summary)
    passed = summary["accepted_for_candidate_adoption"]
    print(
        "STEP_28_4_TERMINAL_ANCHOR_WIDER: "
        f"{'PASS' if passed else 'PARTIAL'} "
        f"({len(summary['runs'])}/{len(conditions)})",
        flush=True,
    )
    return 0 if passed or not summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
