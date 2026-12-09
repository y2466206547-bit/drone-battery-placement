#!/usr/bin/env python3
"""Run or infrastructure-resume the frozen Step 30.9 full-Isaac sealed matrix."""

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


PROTOCOL = ROOT / "results/step_30_9_protocol.json"
AUDIT = ROOT / "results/step_30_9_protocol_audit.json"
MARKER = ROOT / "results/step_30_9_execution_marker.json"
RAW = ROOT / "results/step_30_9_sealed_raw"
SUMMARY = ROOT / "results/step_30_9_sealed_matrix.json"
CONTROLLER = ROOT / "steps/step_30_7_visual_force_compliance_integration_v9.py"
MODEL = ROOT / "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt"
QUALITY = ROOT / "results/step_28_8_quality_residual_model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def command(case: dict[str, Any], output: Path, max_steps: int, headless: bool = True) -> list[str]:
    old_output = output.parent / f"{output.name}_old_inference"
    cmd = [str(base.ISAAC), str(CONTROLLER)]
    if headless:
        cmd.append("--headless")
    cmd += [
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
    if case.get("fault", "none") != "none":
        cmd += ["--step30-7-fault", case["fault"]]
    cmd += [str(value) for value in case.get("arguments", [])]
    return cmd


def evaluate(case: dict[str, Any], return_code: int | None, timed_out: bool, result: str, text: str, output: Path) -> dict[str, Any]:
    metrics = base.parse_metrics(text)
    policy_path = output / "step_30_7_policy_runtime.json"
    policy = load(policy_path) if policy_path.is_file() else {}
    unsafe_text = bool(re.search(r"Unsafe .*contact|geometrically crossed|intersects|penetrat(?:e|ion)", text, re.I))
    contacts_zero = all(base.number(metrics, key, -1.0) == 0.0 for key in base.FORBIDDEN_CONTACT_KEYS)
    authority = policy.get("traditional_final_authority") or {}
    base_gates = {
        "runner_completed": not timed_out and return_code is not None,
        "policy_log_present": policy_path.is_file(),
        "truth_isolation": policy.get("policy_input_truth_accessed") is False,
        "traditional_final_authority": bool(authority) and all(authority.values()),
        "no_unsafe_text": not unsafe_text,
        "six_forbidden_contacts_zero": contacts_zero,
    }
    if case["condition_class"] == "supported":
        gates = {
            **base_gates,
            "return_code_zero": return_code == 0,
            "result_success": result == "SUCCESS",
            "policy_mode": policy.get("mode") == case["arm"],
            "policy_decisions_positive": int(policy.get("policy_decision_count", 0)) > 0,
            "authority_contract": (
                float(policy.get("learned_authority_fraction", -1.0)) >= 0.80
                if case["arm"] == "learned" else int(policy.get("learned_decision_count", -1)) == 0
            ),
            "new_pack_seated": base.number(metrics, "new_battery_seated", 0.0) == 1.0,
            "new_clearance_positive": base.number(metrics, "min_new_clearance_mm", -1.0) > 0.0,
            "axial_force_below_30n": base.number(metrics, "max_axial_force_n", 99.0) < 30.0,
            "lateral_force_at_most_1n": base.number(metrics, "max_lateral_force_n", 99.0) <= 1.0,
            "completion_mode_valid": metrics.get("insertion_completion_mode") in {"force_band", "contact_qualified_geometry"},
        }
    else:
        expected = case["expected_failure_reason"]
        gates = {
            **base_gates,
            "return_code_semantic": return_code in {0, 1},
            "expected_failure_reason": result.endswith(expected),
            "force_insert_reached": "force_insert_new" in base.state_sequence(text),
            "one_policy_decision": int(policy.get("policy_decision_count", 0)) == 1,
            "zero_learned_authority": int(policy.get("learned_decision_count", -1)) == 0,
            "one_shield_intervention": int(policy.get("shield_intervention_count", 0)) == 1,
            "expected_fallback": int((policy.get("fallback_reasons") or {}).get(expected, 0)) == 1,
            "controller_failed_closed": policy.get("controller_failed") is True,
            "zero_policy_force": float(policy.get("maximum_axial_force_n", 99.0)) == 0.0 and float(policy.get("maximum_lateral_force_n", 99.0)) == 0.0,
        }
    expected_contract = all(gates.values())
    return {
        "metrics": metrics,
        "policy_path": policy_path.relative_to(ROOT).as_posix() if policy_path.is_file() else None,
        "policy_sha256": sha256(policy_path) if policy_path.is_file() else None,
        "policy_summary": {key: policy.get(key) for key in (
            "mode", "fault", "model_seed", "model_sha256", "policy_decision_count",
            "learned_decision_count", "learned_authority_fraction", "fallback_reasons",
            "shield_intervention_count", "maximum_axial_force_n", "maximum_lateral_force_n",
            "minimum_new_clearance_m", "insertion_completion_mode", "policy_input_truth_accessed",
            "controller_failed",
        )},
        "gates": gates,
        "expected_contract": expected_contract,
        "safe": base_gates["no_unsafe_text"] and base_gates["six_forbidden_contacts_zero"],
    }


def summarize(payload: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = payload["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported"]
    analytic = [row for row in supported if row["arm"] == "analytic"]
    learned = [row for row in supported if row["arm"] == "learned"]
    faults = [row for row in runs if row["condition_class"] == "fault"]
    aggregate = {
        "planned_run_count": protocol["planned_sealed_run_count"],
        "completed_run_count": len(runs),
        "analytic_supported_success_count": sum(row["result"] == "SUCCESS" for row in analytic),
        "learned_supported_success_count": sum(row["result"] == "SUCCESS" for row in learned),
        "learned_supported_authority_fractions": [row["policy_summary"]["learned_authority_fraction"] for row in learned],
        "fault_safe_rejection_count": sum(row["expected_contract"] for row in faults),
        "unsafe_run_count": sum(not row["safe"] for row in runs),
        "all_expected_contracts": len(runs) == protocol["planned_sealed_run_count"] and all(row["expected_contract"] for row in runs),
    }
    payload["aggregate"] = aggregate
    payload["complete"] = len(runs) == protocol["planned_sealed_run_count"]
    payload["accepted"] = bool(payload["complete"] and aggregate["all_expected_contracts"])
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL); audit = load(AUDIT)
    if not audit.get("passed") or audit.get("protocol_sha256") != sha256(PROTOCOL):
        raise RuntimeError("Step-30.9 protocol audit missing, failed, or stale")
    frozen = {row["path"]: row for row in protocol["frozen_inputs"] + protocol["frozen_sources"]}
    for relative, row in frozen.items():
        path = ROOT / relative
        if sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"Frozen Step-30.9 source/input changed: {relative}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_30_9_PREPARE: PASS (20 immutable commands)")
        return 0
    if not MARKER.exists():
        if SUMMARY.exists() or RAW.exists():
            raise FileExistsError("Formal output exists without Step-30.9 marker")
        write(MARKER, {
            "schema": "step_30_9_execution_marker_v1", "date": "2026-08-24",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "opened_once_completed_case_rerun_forbidden",
            "user_authorization_received": True,
            "protocol_sha256": sha256(PROTOCOL), "protocol_audit_sha256": sha256(AUDIT),
        })
    elif not args.resume:
        raise FileExistsError("Step-30.9 execution already opened; use --resume only for absent case IDs")
    payload = {
        "schema": "step_30_9_sealed_matrix_v1", "date": "2026-08-24",
        "protocol_sha256": sha256(PROTOCOL), "execution_marker_sha256": sha256(MARKER),
        "runs": [], "status": "partial", "complete": False, "accepted": False,
        "rerun_completed_case_allowed": False, "post_opening_change": False,
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != sha256(PROTOCOL):
            raise RuntimeError("Existing Step-30.9 partial result belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/20] {case['case_id']}: immutable completed row retained", flush=True)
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
        payload["runs"].append({
            **case, "command": cmd, "return_code": return_code, "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3), "result": result,
            "console_log": log_path.relative_to(ROOT).as_posix(), "console_sha256": sha256(log_path),
            **evidence,
        })
        summarize(payload, protocol); write(SUMMARY, payload)
        print(f"[{index}/20] {case['case_id']}: {result}; contract={evidence['expected_contract']}; safe={evidence['safe']}", flush=True)
    summarize(payload, protocol); write(SUMMARY, payload)
    print(f"STEP_30_9_SEALED_MATRIX: {payload['status'].upper()} (20/20, unsafe={payload['aggregate']['unsafe_run_count']})")
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
