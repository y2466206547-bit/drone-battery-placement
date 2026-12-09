#!/usr/bin/env python3
"""Run the frozen three-condition Step19.17-v10-R3 measurement probe."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as development  # noqa: E402


PROTOCOL = ROOT / "results/step_19_17_v10r3_force_authority_protocol.json"
AUDIT = ROOT / "results/step_19_17_v10r3_force_authority_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v10r3_force_authority_execution_marker.json"
RAW = ROOT / "results/step_19_17_v10r3_force_authority_raw"
SUMMARY = ROOT / "results/step_19_17_v10r3_force_authority_matrix.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    cmd[1] = str(ROOT / case["controller"])
    return cmd


def number(value: str) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def slash_numbers(value: str) -> list[float] | None:
    values = [number(item) for item in value.split("/")]
    return None if any(item is None for item in values) else [float(item) for item in values]


def fields(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in line.split(", "):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def plateau_markers(text: str) -> list[dict[str, object]]:
    rows = []
    for body in re.findall(r"^STEP19_17_V10R3_PLATEAU_RESULT: (.+)$", text, re.M):
        row = fields(body)
        local = slash_numbers(row.get("left/right/local_total_median_n", ""))
        angles = slash_numbers(row.get("left/right_axis_line_angle_max_deg", ""))
        joints = slash_numbers(row.get("left/right_joint_median_mm", ""))
        targets = slash_numbers(row.get("left/right_target_median_mm", ""))
        lower = slash_numbers(row.get("left/right_lower_margin_min_mm", ""))
        upper = slash_numbers(row.get("left/right_upper_margin_min_mm", ""))
        max_force = slash_numbers(row.get("left/right_max_force_median_n", ""))
        stiffness = slash_numbers(row.get("left/right_stiffness_median_n_per_m", ""))
        rows.append({
            "stage": int(row["stage"]),
            "force_n": number(row.get("force_n")),
            "samples": int(row["samples"]),
            "left_local_normal_median_n": local[0] if local else None,
            "right_local_normal_median_n": local[1] if local else None,
            "local_normal_total_median_n": local[2] if local else None,
            "line_normal_total_median_n": number(row.get("line_total_median_n")),
            "left_force_median_xyz_n": slash_numbers(row.get("left_force_median_xyz_n", "")),
            "right_force_median_xyz_n": slash_numbers(row.get("right_force_median_xyz_n", "")),
            "left_axis_median_xyz": slash_numbers(row.get("left_axis_median_xyz", "")),
            "right_axis_median_xyz": slash_numbers(row.get("right_axis_median_xyz", "")),
            "left_axis_line_angle_max_deg": angles[0] if angles else None,
            "right_axis_line_angle_max_deg": angles[1] if angles else None,
            "aperture_median_mm": number(row.get("aperture_median_mm")),
            "left_joint_median_mm": joints[0] if joints else None,
            "right_joint_median_mm": joints[1] if joints else None,
            "left_target_median_mm": targets[0] if targets else None,
            "right_target_median_mm": targets[1] if targets else None,
            "left_lower_margin_min_mm": lower[0] if lower else None,
            "right_lower_margin_min_mm": lower[1] if lower else None,
            "left_upper_margin_min_mm": upper[0] if upper else None,
            "right_upper_margin_min_mm": upper[1] if upper else None,
            "left_max_force_median_n": max_force[0] if max_force else None,
            "right_max_force_median_n": max_force[1] if max_force else None,
            "left_stiffness_median_n_per_m": stiffness[0] if stiffness else None,
            "right_stiffness_median_n_per_m": stiffness[1] if stiffness else None,
            "max_slip_mm": number(row.get("max_slip_mm")),
            "max_axial_travel_mm": number(row.get("max_axial_travel_mm")),
            "drive_readback_exact": row.get("drive_readback_exact") == "True",
        })
    return rows


def final_marker(text: str) -> dict[str, object]:
    matches = re.findall(r"^STEP19_17_V10R3_FORCE_AUTHORITY_RESULT: (.+)$", text, re.M)
    if not matches:
        return {"present": False}
    row = fields(matches[-1])
    return {
        "present": True,
        "outcome": row.get("outcome"),
        "plateaus": int(row.get("plateaus", "-1")),
        "max_axial_travel_mm": number(row.get("max_axial_travel_mm")),
        "max_grasp_slip_mm": number(row.get("max_grasp_slip_mm")),
        "drive_readback_exact": row.get("drive_readback_exact") == "True",
        "load_transfer_handoff": row.get("load_transfer_handoff") == "True",
        "measurement_only": row.get("measurement_only") == "True",
    }


def evaluate(
    case: dict, return_code: int | None, timed_out: bool, result: str,
    text: str, output: Path,
) -> dict[str, object]:
    plateaus = plateau_markers(text)
    final = final_marker(text)
    inference_path = output.parent / f"{output.name}_old_inference/step_23_7_wrist_old_battery_multiview_shadow.json"
    inference = load(inference_path) if inference_path.is_file() else {}
    truth = inference.get("truth_isolation") or {}
    datum = inference.get("step_24_3_bay_datum_estimate") or {}
    metrics = development.base.parse_metrics(text)
    forbidden_zero = all(
        development.base.number(metrics, key, -1.0) == 0.0
        for key in development.base.FORBIDDEN_CONTACT_KEYS
    )
    expected_forces = [50.0, 45.0, 40.0, 35.0, 50.0]
    plateau_contract = bool(
        len(plateaus) == 5
        and [row["stage"] for row in plateaus] == list(range(5))
        and [row["force_n"] for row in plateaus] == expected_forces
        and all(row["samples"] == 40 for row in plateaus)
        and all(row["drive_readback_exact"] for row in plateaus)
    )
    complete_sentinel = result.startswith("FAILED - STEP19_17_V10R3_DIAGNOSTIC_COMPLETE:")
    safe = bool(
        complete_sentinel
        and not development.exact_unsafe(text)
        and forbidden_zero
        and final.get("max_axial_travel_mm") is not None
        and float(final["max_axial_travel_mm"]) <= 2.0
        and final.get("max_grasp_slip_mm") is not None
        and float(final["max_grasp_slip_mm"]) <= 1.2
        and final.get("load_transfer_handoff") is False
    )
    valid = bool(
        not timed_out
        and return_code is not None
        and complete_sentinel
        and plateau_contract
        and final.get("outcome") == "measurement_complete"
        and final.get("plateaus") == 5
        and final.get("drive_readback_exact") is True
        and final.get("measurement_only") is True
        and "STEP19_17_V10R3_FORCE_AUTHORITY_DIAGNOSTIC:" in text
        and "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text
        and inference_path.is_file()
        and datum.get("accepted") is True
        and truth.get("inference_opened_audit_file") is False
        and truth.get("runtime_object_pose_used") is False
        and truth.get("projected_target_used") is False
        and forbidden_zero
    )
    return {
        "outcome_class": "measurement_complete" if complete_sentinel else "other_failure",
        "plateaus": plateaus,
        "final": final,
        "plateau_contract_valid": plateau_contract,
        "v7_configuration_loaded": "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text,
        "visual_gate_accepted": datum.get("accepted"),
        "truth_isolation": {
            "inference_opened_audit_file": truth.get("inference_opened_audit_file"),
            "runtime_object_pose_used": truth.get("runtime_object_pose_used"),
            "projected_target_used": truth.get("projected_target_used"),
        },
        "old_inference_path": inference_path.relative_to(ROOT).as_posix() if inference_path.is_file() else None,
        "old_inference_sha256": development.sha256(inference_path) if inference_path.is_file() else None,
        "metrics": metrics,
        "contacts": development.contacts(text),
        "six_forbidden_contacts_zero": forbidden_zero,
        "valid_run": valid,
        "safe": safe,
    }


def summarize(payload: dict) -> None:
    rows = payload["runs"]
    per_run = []
    for row in rows:
        plateaus = row["plateaus"]
        totals = [item.get("local_normal_total_median_n") for item in plateaus]
        complete = len(totals) == 5 and all(value is not None for value in totals)
        descending = bool(
            complete
            and all(float(totals[index + 1]) <= float(totals[index]) + 1.0 for index in range(3))
        )
        reduction = bool(complete and float(totals[0]) - float(totals[3]) >= 5.0)
        recovery = bool(complete and float(totals[4]) - float(totals[3]) >= 5.0)
        per_run.append({
            "case_id": row["case_id"],
            "local_normal_total_sequence_n": totals,
            "descending_nonincreasing_with_1n_tolerance": descending,
            "initial_50n_minus_35n_at_least_5n": reduction,
            "recovery_50n_minus_35n_at_least_5n": recovery,
            "force_authority_supported": descending and reduction and recovery,
        })
    measurement_gates = {
        "completed_valid_rows_3_of_3": len(rows) == 3 and all(row["valid_run"] for row in rows),
        "safe_measurements_3_of_3": len(rows) == 3 and all(row["safe"] for row in rows),
        "five_plateaus_3_of_3": len(rows) == 3 and all(len(row["plateaus"]) == 5 for row in rows),
        "drive_readback_exact_3_of_3": len(rows) == 3 and all(row["final"].get("drive_readback_exact") is True for row in rows),
        "no_235n_handoff_3_of_3": len(rows) == 3 and all(row["final"].get("load_transfer_handoff") is False for row in rows),
        "max_axial_travel_at_most_2mm": len(rows) == 3 and all(float(row["final"].get("max_axial_travel_mm", math.inf)) <= 2.0 for row in rows),
        "max_grasp_slip_at_most_1_2mm": len(rows) == 3 and all(float(row["final"].get("max_grasp_slip_mm", math.inf)) <= 1.2 for row in rows),
    }
    force_gates = {
        "descending_local_normal_response_3_of_3": len(per_run) == 3 and all(row["descending_nonincreasing_with_1n_tolerance"] for row in per_run),
        "initial_50n_to_35n_reduction_at_least_5n_3_of_3": len(per_run) == 3 and all(row["initial_50n_minus_35n_at_least_5n"] for row in per_run),
        "35n_to_recovery_50n_increase_at_least_5n_3_of_3": len(per_run) == 3 and all(row["recovery_50n_minus_35n_at_least_5n"] for row in per_run),
    }
    payload["aggregate"] = {
        "planned_run_count": 3,
        "completed_run_count": len(rows),
        "valid_run_count": sum(row["valid_run"] for row in rows),
        "safe_measurement_count": sum(row["safe"] for row in rows),
        "per_run_force_authority": per_run,
        "measurement_gates": measurement_gates,
        "force_authority_gates": force_gates,
    }
    payload["complete"] = len(rows) == 3
    payload["interpretable"] = bool(payload["complete"] and all(measurement_gates.values()))
    payload["force_authority_supported"] = bool(
        payload["interpretable"] and all(force_gates.values())
    )
    payload["status"] = (
        "measurement_semantics_resolved_force_authority_supported"
        if payload["force_authority_supported"]
        else "measurement_semantics_resolved_force_authority_not_supported"
        if payload["interpretable"]
        else "complete_invalid"
        if payload["complete"]
        else "partial"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale v10-R3 force-authority protocol audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen v10-R3 input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V10R3_FORCE_AUTHORITY_PREPARE: PASS (3 commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("v10-R3 output exists without execution marker")
        write(MARKER, {
            "schema": "step_19_17_v10r3_force_authority_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("v10-R3 probe opened; use --resume for absent cases only")
    payload = {
        "schema": "step_19_17_v10r3_force_authority_matrix_v1",
        "date": "2026-08-26",
        "protocol_sha256": development.sha256(PROTOCOL),
        "runs": [],
        "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != development.sha256(PROTOCOL):
            raise RuntimeError("existing v10-R3 matrix belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    total = len(protocol["cases"])
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/{total}] {case['case_id']}: immutable row retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, protocol["execution"]["max_steps"])
        console = output / "console.log"
        started = time.monotonic()
        with console.open("x") as stream:
            return_code, timed_out, text = development.base.stream_process(
                cmd, stream, protocol["execution"]["timeout_s"]
            )
        result = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
        evaluation = evaluate(case, return_code, timed_out, result, text, output)
        payload["runs"].append({
            **case,
            "command": cmd,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3),
            "result": result,
            "console_log": console.relative_to(ROOT).as_posix(),
            "console_sha256": development.sha256(console),
            **evaluation,
        })
        summarize(payload)
        write(SUMMARY, payload)
        print(
            f"[{index}/{total}] {case['condition_id']}: {evaluation['outcome_class']}; "
            f"valid={evaluation['valid_run']}; safe={evaluation['safe']}",
            flush=True,
        )
    summarize(payload)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V10R3_FORCE_AUTHORITY_PROBE: {payload['status'].upper()} (3/3)")
    return 0 if payload["interpretable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
