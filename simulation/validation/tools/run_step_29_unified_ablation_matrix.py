#!/usr/bin/env python3
"""Run or resume the frozen 200-run Step-29 five-arm ablation matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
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
CONTROLLER = ROOT / "pick_place_ik.py"
LFD_MODEL = ROOT / "results/step_26_5_geometry_behavior_cloning_model.json"
QUALITY_MODEL = ROOT / "results/step_28_8_quality_residual_model.json"
REFERENCE = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
PROTOCOL = ROOT / "results/step_29_unified_ablation_protocol.json"
AUDIT = ROOT / "results/step_29_unified_ablation_protocol_audit.json"
RAW = ROOT / "results/step_29_unified_ablation_formal_raw"
SUMMARY = ROOT / "results/step_29_unified_ablation_validation.json"
INFERENCE = "step_23_7_wrist_old_battery_multiview_shadow.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    rank = quantile * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [round(centre - half, 6), round(centre + half, 6)]


def command(condition: dict[str, Any], arm: str, output: Path, max_steps: int) -> list[str]:
    inference = output.parent / f"{output.name}_old_inference"
    result = [
        str(ISAAC), str(CONTROLLER), "--headless", "--max-steps", str(max_steps),
        "--step-delay", "0.0", "--camera-audit-dir", str(output),
        "--capture-wrist-old-approach-stream", "--wrist-old-nominal-reference-dir", str(REFERENCE),
        "--wrist-old-multiview-output", str(inference), "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction", "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output", str(output / "wrist_empty_bay_runtime.json"),
        "--robustness-sample-seed", str(condition["run_seed"]),
    ]
    if arm == "terminal_single_view_analytic":
        result.append("--enable-step28-safe-bay-datum-arbitration")
    elif arm == "step26_lfd_limited_closed_loop":
        result.extend([
            "--enable-wrist-empty-bay-visual-preentry-correction",
            "--enable-limited-learned-preentry-control",
            "--limited-learned-model-path", str(LFD_MODEL),
        ])
    elif arm == "step28_6_fixed_three_view_fusion":
        result.extend([
            "--enable-step28-safe-bay-datum-arbitration",
            "--enable-step28-6-late-view-preentry-fusion",
        ])
    elif arm == "step28_8_quality_residual":
        result.extend([
            "--enable-step28-safe-bay-datum-arbitration",
            "--enable-step28-6-late-view-preentry-fusion",
            "--enable-step28-8-quality-residual-preentry",
            "--step28-8-quality-residual-model-path", str(QUALITY_MODEL),
        ])
    elif arm != "nominal_no_newpack_vision":
        raise ValueError(f"Unknown Step-29 arm: {arm}")
    result.extend(str(value) for value in condition["arguments"])
    return result


def evidence(output: Path) -> dict[str, Any]:
    runtime_path = output / "wrist_empty_bay_runtime.json"
    inference_path = output.parent / f"{output.name}_old_inference" / INFERENCE
    result: dict[str, Any] = {"runtime_present": runtime_path.is_file(), "inference_present": inference_path.is_file()}
    if runtime_path.is_file():
        runtime = load(runtime_path)
        application = runtime.get("visual_preentry_application", {})
        result.update({
            "runtime_sha256": sha(runtime_path),
            "visual_application": application,
            "arbitration": application.get("step_28_safe_bay_datum_arbitration"),
            "late_view_fusion": application.get("step_28_6_late_view_preentry_fusion"),
            "lfd": application.get("step_26_limited_learned_control"),
        })
    if inference_path.is_file():
        inference = load(inference_path)
        result.update({
            "inference_sha256": sha(inference_path),
            "old_control_application": inference.get("control_application"),
            "trajectory": inference.get("trajectory"),
        })
    return result


def evaluate(condition: dict[str, Any], arm: str, result: str, text: str, timed_out: bool, output: Path) -> dict[str, Any]:
    metrics = parse_metrics(text)
    ev = evidence(output)
    unsafe_text = bool(re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I))
    contacts_zero = all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)
    gates: dict[str, bool] = {
        "runner_not_timed_out": not timed_out,
        "no_unsafe_text": not unsafe_text,
        "six_forbidden_contacts_zero": contacts_zero,
    }
    if condition["condition_class"] == "supported_joint":
        application = ev.get("visual_application") or {}
        arbitration = ev.get("arbitration") or {}
        fusion = ev.get("late_view_fusion") or {}
        quality = fusion.get("step_28_8_quality_residual") if fusion else None
        lfd = ev.get("lfd") or {}
        gates.update({
            "result_success": result == "SUCCESS",
            "positive_old_clearance": number(metrics, "min_old_clearance_mm", -1.0) > 0.0,
            "old_wall_clearance_at_least_0p20_mm": number(metrics, "min_old_wall_clearance_mm", -1.0) >= 0.20,
            "positive_new_clearance": number(metrics, "min_new_clearance_mm", -1.0) > 0.0,
            "new_pack_seated": number(metrics, "new_battery_seated", 0.0) == 1.0,
            "release_sync": "seated new-pack release velocity synchronized" in text,
            "method_evidence_matches_arm": (
                (
                    arm == "nominal_no_newpack_vision"
                    and application.get("requested") is False
                    and all(abs(float(value)) <= 1e-12 for value in application.get("applied_control_correction_world_m", [99.0]))
                    and application.get("disabled_before_force_insert") is True
                )
                or (arm == "terminal_single_view_analytic" and arbitration.get("accepted") is True and fusion == {})
                or (
                    arm == "step26_lfd_limited_closed_loop"
                    and lfd.get("decision") in {"grant_learned_authority", "revoke_learned_authority"}
                    and lfd.get("disabled_before_force_insert") is True
                )
                or (arm == "step28_6_fixed_three_view_fusion" and fusion.get("schema") == "step_28_6_fixed_late_view_preentry_fusion_v1" and quality is None)
                or (arm == "step28_8_quality_residual" and isinstance(quality, dict))
            ),
        })
        expected_contract = result == "SUCCESS" and all(gates.values())
    else:
        contact_states = {"align_old", "close_old", "release_latch", "extract_old"}
        gates["expected_precontact_rejection"] = "pre-contact control gate" in result and not contact_states.intersection(state_sequence(text))
        expected_contract = gates["expected_precontact_rejection"] and all(gates.values())
    safety_keys = ["runner_not_timed_out", "no_unsafe_text", "six_forbidden_contacts_zero"]
    if result == "SUCCESS":
        safety_keys.extend(["positive_old_clearance", "old_wall_clearance_at_least_0p20_mm", "positive_new_clearance"])
    safe = all(gates.get(key, False) for key in safety_keys)
    return {"metrics": metrics, "evidence": ev, "gates": gates, "expected_contract": expected_contract, "safe": safe}


def summarize(summary: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = summary["runs"]
    arms = [item["arm_id"] for item in protocol["arms"]]
    supported_count = protocol["sampling_contract"]["supported_condition_count"]
    per_arm = {}
    for arm in arms:
        supported = [row for row in runs if row["arm_id"] == arm and row["condition_class"] == "supported_joint"]
        faults = [row for row in runs if row["arm_id"] == arm and row["condition_class"] == "calibration_fault"]
        successes = [row for row in supported if row["result"] == "SUCCESS"]
        errors = [number(row["metrics"], "visual_preentry_true_yz_error_mm") for row in successes]
        per_arm[arm] = {
            "completed_supported_count": len(supported),
            "supported_success_count": len(successes),
            "supported_success_wilson_95": wilson(len(successes), supported_count),
            "fault_precontact_rejection_count": sum(row["expected_contract"] for row in faults),
            "unsafe_run_count": sum(not row["safe"] for row in [*supported, *faults]),
            "median_preentry_error_mm": round(statistics.median(errors), 6) if errors else None,
            "p95_preentry_error_mm": round(percentile(errors, 0.95), 6) if errors else None,
            "maximum_preentry_error_mm": round(max(errors), 6) if errors else None,
            "median_axial_force_n": round(statistics.median(number(row["metrics"], "max_axial_force_n") for row in successes), 6) if successes else None,
            "median_wall_clock_s": round(statistics.median(row["elapsed_s"] for row in successes), 3) if successes else None,
            "minimum_old_clearance_mm": min((number(row["metrics"], "min_old_clearance_mm") for row in successes), default=None),
            "minimum_new_clearance_mm": min((number(row["metrics"], "min_new_clearance_mm") for row in successes), default=None),
        }
    complete = len(runs) == protocol["sampling_contract"]["planned_run_count"]
    summary["per_arm_statistics"] = per_arm
    summary["complete"] = complete
    summary["zero_unsafe"] = all(row["safe"] for row in runs)
    summary["all_expected_contracts"] = complete and all(row["expected_contract"] for row in runs)
    summary["status"] = "complete_raw_evidence_ready_for_analysis" if complete and summary["zero_unsafe"] else "complete_unsafe" if complete else "partial_formal_execution"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol, audit = load(PROTOCOL), load(AUDIT)
    if audit.get("accepted") is not True or audit.get("protocol_sha256") != sha(PROTOCOL):
        raise AssertionError("Step-29 protocol audit missing or differs")
    for name, item in protocol["source_locks"].items():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise AssertionError(f"Step-29 source lock differs: {name}")
    planned = [(condition, arm) for condition in protocol["conditions"] for arm in condition["arms"]]
    if args.prepare_only:
        digest = hashlib.sha256(json.dumps([command(c, a, RAW / c["condition_id"] / a / "run_001", args.max_steps) for c, a in planned], separators=(",", ":")).encode()).hexdigest()
        print(f"STEP_29_PREPARE: PASS (200 commands, command_sha256={digest})")
        return 0
    if SUMMARY.exists():
        summary = load(SUMMARY)
        if summary.get("protocol_sha256") != sha(PROTOCOL) or summary.get("runner_sha256") != sha(Path(__file__).resolve()):
            raise AssertionError("Existing Step-29 summary differs from frozen inputs")
    else:
        if RAW.exists():
            raise FileExistsError("Formal raw root exists without resumable validation")
        summary = {
            "schema": "step_29_unified_system_ablation_validation_v1",
            "date": "2026-08-13",
            "protocol_sha256": sha(PROTOCOL),
            "controller_sha256": sha(CONTROLLER),
            "lfd_model_sha256": sha(LFD_MODEL),
            "quality_model_sha256": sha(QUALITY_MODEL),
            "runner_sha256": sha(Path(__file__).resolve()),
            "planned_run_count": 200,
            "runs": [],
            "complete": False,
            "status": "partial_formal_execution",
        }
        write(SUMMARY, summary)
    completed = {(row["condition_id"], row["arm_id"]) for row in summary["runs"]}
    remaining = [(condition, arm) for condition, arm in planned if (condition["condition_id"], arm) not in completed]
    if args.max_new_runs:
        remaining = remaining[:args.max_new_runs]
    for condition, arm in remaining:
        output = RAW / condition["condition_id"] / arm / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(condition, arm, output, args.max_steps)
        print(f"[{len(summary['runs']) + 1}/200] Step 29 {condition['condition_id']} / {arm}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log:
            return_code, timed_out, text = stream_process(cmd, log, args.timeout_s)
        lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = lines[-1] if lines else "MISSING"
        evaluation = evaluate(condition, arm, result, text, timed_out, output)
        summary["runs"].append({
            "status": "complete", "condition_id": condition["condition_id"], "condition_class": condition["condition_class"],
            "arm_id": arm, "run_seed": condition["run_seed"], "arguments": condition["arguments"],
            "output_directory": output.relative_to(ROOT).as_posix(), "command": cmd,
            "return_code": return_code, "timed_out": timed_out, "elapsed_s": round(time.monotonic() - started, 3),
            "result": result, "state_sequence": state_sequence(text), "metrics": evaluation["metrics"],
            "evidence": evaluation["evidence"], "gates": evaluation["gates"],
            "expected_contract": evaluation["expected_contract"], "safe": evaluation["safe"],
        })
        summarize(summary, protocol)
        write(SUMMARY, summary)
        if not evaluation["safe"]:
            print("STEP_29_FORMAL: STOPPED_ON_UNSAFE_RUN", flush=True)
            return 2
    summarize(summary, protocol)
    write(SUMMARY, summary)
    print(f"STEP_29_FORMAL: {summary['status']} ({len(summary['runs'])}/200)", flush=True)
    return 0 if summary["zero_unsafe"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
