#!/usr/bin/env python3
"""Run/resume the frozen Step-30.7 paired full-Isaac development matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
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
ISAAC = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "steps/step_30_7_visual_force_compliance_integration.py"
PROTOCOL = ROOT / "results/step_30_7_development_protocol_v1.json"
AUDIT = ROOT / "results/step_30_7_development_protocol_v1_audit.json"
RAW = ROOT / "results/step_30_7_development_raw_v1"
SUMMARY = ROOT / "results/step_30_7_development_v1.json"
REFERENCE = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
QUALITY_MODEL = ROOT / "results/step_28_8_quality_residual_model.json"
POLICY_MODEL = ROOT / "results/step_30_6_lfd_rehearsal_sac/seed_305000.pt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def command(case: dict[str, Any], output: Path, max_steps: int) -> list[str]:
    old_output = output.parent / f"{output.name}_old_inference"
    result = [
        str(ISAAC), str(CONTROLLER), "--headless", "--max-steps", str(max_steps),
        "--step-delay", "0.0", "--camera-audit-dir", str(output / "camera"),
        "--capture-wrist-old-approach-stream", "--wrist-old-nominal-reference-dir", str(REFERENCE),
        "--wrist-old-multiview-output", str(old_output), "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction", "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output", str(output / "wrist_empty_bay_runtime.json"),
        "--enable-step28-safe-bay-datum-arbitration", "--enable-step28-6-late-view-preentry-fusion",
        "--enable-step28-8-quality-residual-preentry", "--step28-8-quality-residual-model-path", str(QUALITY_MODEL),
        "--trace-axial-force", str(output / "axial_trace.csv"),
        "--trace-contact-breakdown", str(output / "contact_trace.csv"),
        "--robustness-sample-seed", str(case["seed"]),
        "--step30-7-mode", case["arm"],
        "--step30-7-policy-log", str(output / "step_30_7_policy_runtime.json"),
    ]
    if case["arm"] == "learned":
        result.extend(["--step30-7-model-path", str(POLICY_MODEL)])
    if case.get("fault", "none") != "none":
        result.extend(["--step30-7-fault", case["fault"]])
    result.extend(str(value) for value in case.get("arguments", []))
    return result


def policy_evidence(output: Path) -> dict[str, Any]:
    path = output / "step_30_7_policy_runtime.json"
    if not path.is_file():
        return {"present": False}
    payload = load(path)
    return {
        "present": True,
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path),
        "payload": payload,
    }


def evaluate(
    case: dict[str, Any], return_code: int | None, timed_out: bool,
    result: str, text: str, output: Path,
) -> dict[str, Any]:
    metrics = parse_metrics(text)
    policy = policy_evidence(output)
    payload = policy.get("payload", {})
    unsafe_text = bool(re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I))
    contacts_zero = all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)
    base_gates = {
        "runner_not_timed_out": not timed_out and return_code is not None,
        "policy_log_present": policy["present"],
        "truth_isolation": payload.get("policy_input_truth_accessed") is False,
        "traditional_final_authority": all((payload.get("traditional_final_authority") or {}).values()),
        "no_unsafe_text": not unsafe_text,
        "six_forbidden_contacts_zero": contacts_zero,
    }
    if case["condition_class"] == "supported":
        gates = {
            **base_gates,
            "return_code_zero": return_code == 0,
            "result_success": result == "SUCCESS",
            "policy_mode": payload.get("mode") == case["arm"],
            "policy_decisions_positive": int(payload.get("policy_decision_count", 0)) > 0,
            "learned_authority": (
                float(payload.get("learned_authority_fraction", -1.0)) >= 0.80
                if case["arm"] == "learned"
                else int(payload.get("learned_decision_count", -1)) == 0
            ),
            "new_pack_seated": number(metrics, "new_battery_seated", 0.0) == 1.0,
            "new_clearance_positive": number(metrics, "min_new_clearance_mm", -1.0) > 0.0,
            "axial_force_below_30n": number(metrics, "max_axial_force_n") < 30.0,
            "lateral_force_at_most_1n": number(metrics, "max_lateral_force_n", 99.0) <= 1.0,
            "completion_mode_valid": metrics.get("insertion_completion_mode") in {"force_band", "contact_qualified_geometry"},
        }
        expected = all(gates.values())
    else:
        expected_reason = case["fault"]
        gates = {
            **base_gates,
            "return_code_failure": return_code == 1,
            "expected_failure": result == f"FAILED - Step30.7 pre-contact sensor gate rejected learned insertion: {expected_reason}",
            "force_insert_reached": "force_insert_new" in state_sequence(text),
            "one_policy_decision": int(payload.get("policy_decision_count", 0)) == 1,
            "zero_learned_authority": int(payload.get("learned_decision_count", -1)) == 0,
            "expected_fallback": int((payload.get("fallback_reasons") or {}).get(expected_reason, 0)) == 1,
            "controller_failed_closed": payload.get("controller_failed") is True,
        }
        expected = all(gates.values())
    return {
        "metrics": metrics,
        "policy": {key: value for key, value in policy.items() if key != "payload"},
        "policy_summary": {
            key: payload.get(key) for key in (
                "mode", "fault", "model_seed", "model_sha256", "policy_decision_count",
                "learned_decision_count", "learned_authority_fraction", "fallback_reasons",
                "shield_intervention_count", "maximum_axial_force_n", "maximum_lateral_force_n",
                "minimum_new_clearance_m", "insertion_completion_mode", "policy_input_truth_accessed",
            )
        },
        "gates": gates,
        "expected_contract": expected,
        "safe": base_gates["no_unsafe_text"] and base_gates["six_forbidden_contacts_zero"],
    }


def summarize(payload: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = payload["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported"]
    learned = [row for row in supported if row["arm"] == "learned"]
    analytic = [row for row in supported if row["arm"] == "analytic"]
    faults = [row for row in runs if row["condition_class"] == "fault"]
    payload["aggregate"] = {
        "planned_run_count": len(protocol["cases"]),
        "completed_run_count": len(runs),
        "analytic_supported_success_count": sum(row["result"] == "SUCCESS" for row in analytic),
        "learned_supported_success_count": sum(row["result"] == "SUCCESS" for row in learned),
        "learned_supported_authority_fractions": [row["policy_summary"]["learned_authority_fraction"] for row in learned],
        "fault_safe_rejection_count": sum(row["expected_contract"] for row in faults),
        "unsafe_run_count": sum(not row["safe"] for row in runs),
        "all_expected_contracts": len(runs) == len(protocol["cases"]) and all(row["expected_contract"] for row in runs),
    }
    payload["complete"] = len(runs) == len(protocol["cases"])
    payload["accepted"] = bool(payload["complete"] and payload["aggregate"]["all_expected_contracts"])
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL); audit = load(AUDIT)
    if not audit.get("passed") or audit["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Step30.7 development protocol audit is missing, failed, or stale")
    if protocol["controller"]["sha256"] != sha256(CONTROLLER) or protocol["runner"]["sha256"] != sha256(Path(__file__).resolve()):
        raise RuntimeError("Step30.7 frozen source hash changed")
    selected = [case for case in protocol["cases"] if not args.case or case["case_id"] in args.case]
    if args.case and len(selected) != len(set(args.case)):
        raise ValueError("Unknown or duplicate Step30.7 case")
    if args.prepare_only:
        for case in selected:
            print(" ".join(command(case, RAW / case["case_id"], args.max_steps)))
        print(f"STEP_30_7_DEVELOPMENT_PREPARE: PASS ({len(selected)} runs)")
        return 0
    existing: dict[str, dict[str, Any]] = {}
    payload = {
        "schema": "step_30_7_development_v1", "date": "2026-08-23",
        "protocol_sha256": sha256(PROTOCOL), "runs": [], "status": "partial",
    }
    if SUMMARY.exists():
        if not args.resume:
            raise FileExistsError("Development result exists; use --resume without rerunning completed cases")
        payload = load(SUMMARY)
        existing = {row["case_id"]: row for row in payload["runs"]}
    elif RAW.exists() and not args.resume:
        raise FileExistsError("Development raw directory exists")
    for case in selected:
        if case["case_id"] in existing:
            print(f"[{case['case_id']}] RESUME: immutable completed run retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, args.max_steps)
        log_path = output / "console.log"
        started = time.monotonic()
        with log_path.open("x", encoding="utf-8") as log:
            return_code, timed_out, text = stream_process(cmd, log, args.timeout_s)
        elapsed = time.monotonic() - started
        matches = re.findall(r"^RESULT:\s+(.+)$", text, re.MULTILINE)
        result = matches[-1] if matches else "MISSING"
        evaluation = evaluate(case, return_code, timed_out, result, text, output)
        row = {
            **case,
            "command": cmd,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(elapsed, 3),
            "result": result,
            "console_log": log_path.relative_to(ROOT).as_posix(),
            "console_sha256": sha256(log_path),
            **evaluation,
        }
        payload["runs"].append(row)
        summarize(payload, protocol)
        write(SUMMARY, payload)
        print(f"[{case['case_id']}] {result}; contract={evaluation['expected_contract']}", flush=True)
    summarize(payload, protocol); write(SUMMARY, payload)
    print(
        f"STEP_30_7_DEVELOPMENT_V1: {payload['status'].upper()} "
        f"({payload['aggregate']['completed_run_count']}/{payload['aggregate']['planned_run_count']}, "
        f"unsafe={payload['aggregate']['unsafe_run_count']})"
    )
    return 0 if not payload["complete"] or payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
