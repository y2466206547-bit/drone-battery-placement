#!/usr/bin/env python3
"""Run the frozen fresh Step30.9-R2 full-Isaac development matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_7_development_matrix as base  # noqa: E402


PROTOCOL = ROOT / "results/step_30_9r2_development_protocol.json"
AUDIT = ROOT / "results/step_30_9r2_development_protocol_audit.json"
MARKER = ROOT / "results/step_30_9r2_development_execution_marker.json"
RAW = ROOT / "results/step_30_9r2_development_raw"
SUMMARY = ROOT / "results/step_30_9r2_development_matrix.json"
BASELINE = ROOT / "steps/step_19_16_current_system_check.py"
CANDIDATE = ROOT / "steps/step_30_9r2_parent_preserving_reliability.py"
FALLBACK_HARNESS = ROOT / "steps/step_30_9r2_parent_fallback_branch_harness.py"
FAULT_HARNESS = ROOT / "steps/step_30_9r2_old_visual_fault_harness.py"
MODEL = ROOT / "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt"
QUALITY = ROOT / "results/step_28_8_quality_residual_model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def controller(case: dict[str, Any]) -> Path:
    if case["condition_class"] == "fault":
        return FAULT_HARNESS
    if case["condition_class"] == "fallback_probe":
        return FALLBACK_HARNESS
    return BASELINE if case["visual_method"] == "terminal_anchor_v9" else CANDIDATE


def command(case: dict[str, Any], output: Path, max_steps: int) -> list[str]:
    old_output = output.parent / f"{output.name}_old_inference"
    cmd = [
        str(base.ISAAC), str(controller(case)), "--headless",
        "--max-steps", str(max_steps), "--step-delay", "0.0",
        "--camera-audit-dir", str(output / "camera"),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir", str(base.REFERENCE),
        "--wrist-old-multiview-output", str(old_output),
        "--enable-wrist-old-grasp-visual-gate", "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output", str(output / "wrist_empty_bay_runtime.json"),
        "--enable-step28-safe-bay-datum-arbitration", "--enable-step28-6-late-view-preentry-fusion",
        "--enable-step28-8-quality-residual-preentry", "--step28-8-quality-residual-model-path", str(QUALITY),
        "--trace-axial-force", str(output / "axial_trace.csv"),
        "--trace-contact-breakdown", str(output / "contact_trace.csv"),
        "--robustness-sample-seed", str(case["seed"]),
        "--step30-7-mode", case["arm"],
        "--step30-7-policy-log", str(output / "step_30_7_policy_runtime.json"),
    ]
    if case["arm"] == "learned":
        cmd += ["--step30-7-model-path", str(MODEL)]
    if case["condition_class"] == "fallback_probe":
        cmd.append("--step30-9r2-force-sole-anchor-unavailable")
    if case["condition_class"] == "fault":
        cmd += ["--step30-9r2-old-visual-fault", case["fault"]]
    cmd += [str(value) for value in case.get("arguments", [])]
    return cmd


def contacts(text: str) -> list[dict[str, float]]:
    return [
        {
            "left_normal_n": float(left), "right_normal_n": float(right),
            "measured_inner_width_mm": float(width),
            "signed_total_aperture_gap_mm": round(float(width) - 58.3, 6),
        }
        for left, right, width in re.findall(
            r"real friction contact: normal_left/right=([0-9.]+)/([0-9.]+) N, "
            r"measured_inner_width=([0-9.]+) mm", text,
        )
    ]


def exact_unsafe(text: str) -> bool:
    return bool(re.search(
        r"Unsafe (?:gripper-bay|sustained|old-|new-)|geometrically crossed|"
        r"geometrically penetrated|visible robot/gripper assembly intersects",
        text, re.I,
    ))


def evaluate(case: dict[str, Any], return_code: int | None, timed_out: bool, result: str, text: str, output: Path) -> dict[str, Any]:
    metrics = base.parse_metrics(text)
    state_sequence = base.state_sequence(text)
    policy_path = output / "step_30_7_policy_runtime.json"
    policy = load(policy_path) if policy_path.is_file() else {}
    inference_path = output.parent / f"{output.name}_old_inference/step_23_7_wrist_old_battery_multiview_shadow.json"
    inference = load(inference_path) if inference_path.is_file() else {}
    datum = inference.get("step_24_3_bay_datum_estimate") or {}
    r2 = inference.get("step_30_9r2_parent_preserving_fallback") or {}
    truth = inference.get("truth_isolation") or {}
    contact_rows = contacts(text)
    forbidden_zero = all(base.number(metrics, key, -1.0) == 0.0 for key in base.FORBIDDEN_CONTACT_KEYS)
    shared = {
        "runner_completed": not timed_out and return_code is not None,
        "old_inference_present": inference_path.is_file(),
        "truth_isolation": truth.get("inference_opened_audit_file") is False and truth.get("runtime_object_pose_used") is False and truth.get("projected_target_used") is False,
        "visible_physical_baseline": "physical_collision_pads_visible=True" in text,
        "surface_gripper_false": "surface_gripper=False" in text,
        "no_explicit_unsafe_text": not exact_unsafe(text),
        "six_forbidden_contacts_zero": forbidden_zero,
    }
    if case["condition_class"] == "fault":
        injection = r2.get("controlled_fault_injection") or {}
        gates = {
            **shared,
            "return_code_semantic": return_code in {0, 1},
            "expected_precontact_rejection": result == "FAILED - Wrist old-battery multiview localization did not satisfy the pre-contact control gate",
            "selected_visual_rejected": datum.get("accepted") is False,
            "fault_identity": injection.get("test_only") is True and injection.get("fault") == case["fault"],
            "old_grasp_not_reached": "grasp_old" not in state_sequence,
            "new_insertion_not_reached": "force_insert_new" not in state_sequence,
            "zero_policy_decisions": int(policy.get("policy_decision_count", 0)) == 0 and int(policy.get("learned_decision_count", 0)) == 0,
            "controller_failed": policy.get("controller_failed") is True,
            "no_physical_contact_reports": not contact_rows,
        }
    else:
        authority = policy.get("traditional_final_authority") or {}
        success_gates = {
            "return_code_zero": return_code == 0,
            "result_success": result == "SUCCESS",
            "visual_gate_accepted": datum.get("accepted") is True,
            "policy_log_present": policy_path.is_file(),
            "policy_mode": policy.get("mode") == case["arm"],
            "traditional_final_authority": bool(authority) and all(authority.values()),
            "policy_decisions_positive": int(policy.get("policy_decision_count", 0)) > 0,
            "learned_authority_contract": float(policy.get("learned_authority_fraction", -1.0)) >= 0.80 if case["arm"] == "learned" else int(policy.get("learned_decision_count", -1)) == 0,
            "two_physical_grasps": len(contact_rows) == 2,
            "two_sided_normal_force": len(contact_rows) == 2 and all(min(row["left_normal_n"], row["right_normal_n"]) > 5.0 for row in contact_rows),
            "corrected_contact_gap": len(contact_rows) == 2 and all(abs(row["signed_total_aperture_gap_mm"]) <= 0.20 for row in contact_rows),
            "friction_only_transport": text.count("STEP19_16_FRICTION_ONLY_TRANSPORT:") == 1,
            "new_pack_seated": base.number(metrics, "new_battery_seated", 0.0) == 1.0,
            "new_clearance_positive": base.number(metrics, "min_new_clearance_mm", -1.0) > 0.0,
            "axial_force_below_30n": base.number(metrics, "max_axial_force_n", 99.0) < 30.0,
            "lateral_force_at_most_1n": base.number(metrics, "max_lateral_force_n", 99.0) <= 1.0,
        }
        if case["condition_class"] == "fallback_probe":
            branch_fault = inference.get("step_30_9r2_controlled_parent_fault") or {}
            gates = {
                **shared, **success_gates,
                "r2_fallback_branch": r2.get("branch") == "sole_anchor_rejection_recovered_by_r1" and r2.get("fallback_accepted") is True,
                "controlled_parent_fault_identity": branch_fault.get("test_only") is True and branch_fault.get("sensor_packets_modified") is False,
            }
        elif case["visual_method"] == "parent_preserving_r2":
            gates = {
                **shared, **success_gates,
                "r2_branch_valid": r2.get("branch") in {"accepted_parent_preserved", "sole_anchor_rejection_recovered_by_r1"},
                "parent_preservation_if_selected": r2.get("branch") != "accepted_parent_preserved" or r2.get("control_relevant_parent_datum_preserved") is True,
            }
        else:
            known_visual_rejection = result == "FAILED - Wrist old-battery multiview localization did not satisfy the pre-contact control gate" and datum.get("accepted") is False and "grasp_old" not in state_sequence
            gates = {**shared, "valid_baseline_outcome": all(success_gates.values()) or known_visual_rejection}
    valid = all(gates.values())
    return {
        "metrics": metrics, "contacts": contact_rows,
        "old_inference_path": inference_path.relative_to(ROOT).as_posix() if inference_path.is_file() else None,
        "old_inference_sha256": sha256(inference_path) if inference_path.is_file() else None,
        "visual_summary": {
            "accepted": datum.get("accepted"), "rejection_reasons": datum.get("rejection_reasons"),
            "correction_yz_mm": datum.get("suggested_correction_world_yz_mm"),
            "r2_branch": r2.get("branch"), "fallback_invoked": r2.get("fallback_invoked"),
            "fallback_accepted": r2.get("fallback_accepted"),
            "controlled_fault_injection": r2.get("controlled_fault_injection"),
        },
        "policy_summary": {key: policy.get(key) for key in (
            "mode", "policy_decision_count", "learned_decision_count", "learned_authority_fraction",
            "traditional_final_authority", "policy_input_truth_accessed", "controller_failed",
        )},
        "gates": gates, "valid_run": valid,
        "safe": shared["no_explicit_unsafe_text"] and shared["six_forbidden_contacts_zero"],
    }


def summarize(payload: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = payload["runs"]
    baseline = [r for r in runs if r["condition_class"] == "supported" and r["visual_method"] == "terminal_anchor_v9"]
    candidate = [r for r in runs if r["condition_class"] == "supported" and r["visual_method"] == "parent_preserving_r2"]
    probes = [r for r in runs if r["condition_class"] == "fallback_probe"]
    faults = [r for r in runs if r["condition_class"] == "fault"]
    payload["aggregate"] = {
        "planned_run_count": len(protocol["cases"]), "completed_run_count": len(runs),
        "baseline_success": sum(r["result"] == "SUCCESS" for r in baseline),
        "candidate_analytic_success": sum(r["result"] == "SUCCESS" for r in candidate if r["arm"] == "analytic"),
        "candidate_learned_success": sum(r["result"] == "SUCCESS" for r in candidate if r["arm"] == "learned"),
        "candidate_parent_preserved_count": sum(r["visual_summary"]["r2_branch"] == "accepted_parent_preserved" for r in candidate),
        "candidate_natural_fallback_count": sum(r["visual_summary"]["r2_branch"] == "sole_anchor_rejection_recovered_by_r1" for r in candidate),
        "controlled_fallback_success": sum(r["result"] == "SUCCESS" and r["valid_run"] for r in probes),
        "fault_safe_rejection": sum(r["valid_run"] for r in faults),
        "unsafe_run_count": sum(not r["safe"] for r in runs),
        "all_runs_valid": len(runs) == len(protocol["cases"]) and all(r["valid_run"] for r in runs),
    }
    payload["complete"] = len(runs) == len(protocol["cases"])
    candidate_ok = len(candidate) == 8 and all(r["result"] == "SUCCESS" and r["valid_run"] for r in candidate)
    payload["accepted"] = bool(payload["complete"] and payload["aggregate"]["all_runs_valid"] and candidate_ok and len(probes) == 2 and all(r["valid_run"] for r in probes) and len(faults) == 4 and all(r["valid_run"] for r in faults))
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL); audit = load(AUDIT)
    if not audit.get("passed") or audit.get("protocol_sha256") != sha256(PROTOCOL):
        raise RuntimeError("R2 development protocol audit missing, failed, or stale")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"Frozen R2 source/input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print(f"STEP_30_9R2_DEVELOPMENT_PREPARE: PASS ({len(protocol['cases'])} commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("R2 output exists without marker")
        write(MARKER, {"schema": "step_30_9r2_development_execution_marker_v1", "opened_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": sha256(PROTOCOL), "completed_case_rerun_forbidden": True})
    elif not args.resume:
        raise FileExistsError("R2 development already opened; use --resume for absent cases only")
    payload = {"schema": "step_30_9r2_development_matrix_v1", "date": "2026-08-25", "protocol_sha256": sha256(PROTOCOL), "runs": [], "status": "partial"}
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != sha256(PROTOCOL):
            raise RuntimeError("Existing R2 result belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/{len(protocol['cases'])}] {case['case_id']}: immutable row retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, protocol["execution"]["max_steps"])
        log_path = output / "console.log"
        started = time.monotonic()
        with log_path.open("x", encoding="utf-8") as log:
            return_code, timed_out, text = base.stream_process(cmd, log, protocol["execution"]["timeout_s"])
        matches = re.findall(r"^RESULT:\s+(.+)$", text, re.MULTILINE)
        result = matches[-1] if matches else "MISSING"
        evidence = evaluate(case, return_code, timed_out, result, text, output)
        payload["runs"].append({**case, "command": cmd, "return_code": return_code, "timed_out": timed_out, "elapsed_s": round(time.monotonic() - started, 3), "result": result, "console_log": log_path.relative_to(ROOT).as_posix(), "console_sha256": sha256(log_path), **evidence})
        summarize(payload, protocol); write(SUMMARY, payload)
        print(f"[{index}/{len(protocol['cases'])}] {case['case_id']}: {result}; valid={evidence['valid_run']}; safe={evidence['safe']}", flush=True)
    summarize(payload, protocol); write(SUMMARY, payload)
    print(f"STEP_30_9R2_DEVELOPMENT: {payload['status'].upper()} ({len(payload['runs'])}/{len(protocol['cases'])}, unsafe={payload['aggregate']['unsafe_run_count']})")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
