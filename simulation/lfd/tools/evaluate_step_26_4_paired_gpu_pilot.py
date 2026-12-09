#!/usr/bin/env python3
"""Independently evaluate the frozen Step-26.4 paired GPU pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL_PATH = RESULTS / "step_26_1_limited_closed_loop_protocol.json"
MANIFEST_PATH = RESULTS / "step_26_4_paired_gpu_run_manifest.json"
OUTPUT = RESULTS / "step_26_4_paired_gpu_evaluation.json"
SUMMARY = RESULTS / "step_26_4_paired_gpu_summary.md"
CONTROLLER = ROOT / "pick_place_ik.py"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def close_list(left: list[float], right: list[float], tolerance: float = 1e-9) -> bool:
    return len(left) == len(right) and all(abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right))


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    protocol = load_json(PROTOCOL_PATH)
    manifest = load_json(MANIFEST_PATH)
    pilot = protocol["paired_gpu_pilot"]
    gate = protocol["supervisory_gate"]
    authority = protocol["authority"]
    runs = manifest["runs"]

    require(manifest["schema"] == "step_26_4_paired_gpu_run_manifest_v1", "manifest_schema")
    require(manifest["complete"], "manifest_complete")
    require(manifest["planned_run_count"] == 8 == len(runs), "eight_runs")
    require(manifest["condition_count"] == 4, "four_conditions")
    require(manifest["protocol_sha256"] == sha256(PROTOCOL_PATH), "protocol_hash")
    require(manifest["controller_sha256"] == sha256(CONTROLLER), "controller_hash")
    require(manifest["model_sha256"] == sha256(MODEL), "model_hash")
    require(not manifest["video_created"], "no_video")

    expected_conditions = {row["condition_id"]: row for row in pilot["conditions"]}
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    loaded: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    for index, row in enumerate(runs):
        prefix = f"run_{index + 1}"
        condition_id = row["condition_id"]
        arm = row["arm"]
        require(condition_id in expected_conditions, f"{prefix}_condition")
        require(arm in {"frozen_analytical", "limited_learned"}, f"{prefix}_arm")
        require(row["seed"] == expected_conditions[condition_id]["seed"], f"{prefix}_seed")
        require(close_list(row["bay_body_translation_error_mm"], expected_conditions[condition_id]["bay_body_translation_error_mm"]), f"{prefix}_perturbation")
        require(row["return_code"] == 0 and not row["timed_out"], f"{prefix}_process")
        require(row["result"] == "SUCCESS", f"{prefix}_success")
        require(not row["unsafe_text_detected"], f"{prefix}_no_unsafe_text")
        require(row["runtime_present"], f"{prefix}_runtime_present")
        output_dir = ROOT / row["output_directory"]
        runtime_path = output_dir / "step_26_runtime.json"
        log_path = output_dir / "run.log"
        require(runtime_path.is_file() and log_path.is_file(), f"{prefix}_evidence_files")
        runtime = load_json(runtime_path)
        log = log_path.read_text(encoding="utf-8", errors="replace")
        application = runtime["visual_preentry_application"]
        metrics = row["metrics"]
        require(application["accepted"] and application["applied_to_contact_free_preentry_control"], f"{prefix}_analytical_supervisor_accept")
        require(application["disabled_before_force_insert"], f"{prefix}_visual_disabled_before_contact")
        require(metrics["visual_preentry_executed"] == 1, f"{prefix}_visual_executed")
        require(float(metrics["visual_preentry_true_yz_error_mm"]) <= float(pilot["preentry_true_yz_error_mm_max"]), f"{prefix}_preentry_error")
        require(metrics["new_battery_seated"] == 1, f"{prefix}_new_battery_seated")
        require(float(metrics["max_lateral_force_n"]) == 0.0, f"{prefix}_zero_insertion_lateral_force")
        for metric in (
            "max_gripper_bay_force_n",
            "max_battery_carrier_force_n",
            "max_gripper_carrier_force_n",
            "max_robot_carrier_force_n",
        ):
            require(float(metrics[metric]) == 0.0, f"{prefix}_{metric}_zero")
        require(float(metrics["min_new_clearance_mm"]) > 0.0, f"{prefix}_positive_new_clearance")

        learned = application.get("step_26_limited_learned_control")
        if arm == "frozen_analytical":
            require(learned is None, f"{prefix}_learned_absent")
        else:
            require(isinstance(learned, dict), f"{prefix}_learned_record")
            require(learned["decision"] == "grant_limited_learned_authority", f"{prefix}_authority_decision")
            require(learned["learned_authority_granted"], f"{prefix}_authority_granted")
            require(learned["learned_control_event_count"] == authority["maximum_learned_control_events_per_complete_run"], f"{prefix}_one_event")
            require(learned["eligible_consensus_frame_count"] >= gate["minimum_consensus_frames"], f"{prefix}_minimum_frames")
            candidate = [float(value) for value in learned["candidate_learned_correction_yz_mm"]]
            applied = [float(value) for value in learned["learned_control_applied_yz_mm"]]
            effective = [float(value) for value in learned["effective_preentry_correction_yz_mm"]]
            require(close_list(candidate, applied) and close_list(candidate, effective), f"{prefix}_candidate_controls_reference")
            require(max(abs(value) for value in candidate) <= gate["learned_single_axis_mm_max"], f"{prefix}_axis_limit")
            require(sum(value * value for value in candidate) ** 0.5 <= gate["learned_norm_mm_max"], f"{prefix}_norm_limit")
            require(float(learned["maximum_learned_frame_residual_mm"]) <= gate["learned_per_frame_median_residual_mm_max"], f"{prefix}_frame_residual")
            require(float(learned["learned_expert_disagreement_mm"]) <= gate["learned_expert_aggregate_disagreement_mm_max"], f"{prefix}_expert_disagreement")
            require(learned["integration_enabled"] and learned["learned_output_controls_robot"], f"{prefix}_actual_control")
            require(float(learned["world_x_control_mm"]) == 0.0, f"{prefix}_zero_x")
            require(not learned["rotation_control"] and not learned["contact_phase_control"], f"{prefix}_no_rotation_or_contact")
            require(learned["disabled_before_force_insert"], f"{prefix}_learned_disabled_before_contact")
            fused = [float(value) for value in learned["controller_fused_correction_world_m"]]
            require(len(fused) == 3 and fused[0] == 0.0, f"{prefix}_fused_zero_x")
            require(sum((1000.0 * value) ** 2 for value in fused) ** 0.5 <= gate["final_fused_correction_norm_mm_max"], f"{prefix}_fused_norm")

        state_sequence = re.findall(r"^STATE -> ([A-Za-z0-9_]+)$", log, re.MULTILINE)
        require(bool(state_sequence) and "force_insert_new" in state_sequence, f"{prefix}_state_sequence")
        loaded[(condition_id, arm)] = (runtime, log)
        grouped.setdefault(condition_id, {})[arm] = row

    require(set(grouped) == set(expected_conditions), "condition_set")
    require(all(set(pair) == {"frozen_analytical", "limited_learned"} for pair in grouped.values()), "complete_pairs")

    pair_results = []
    for condition_id in expected_conditions:
        analytical = grouped[condition_id]["frozen_analytical"]
        learned = grouped[condition_id]["limited_learned"]
        analytical_runtime, analytical_log = loaded[(condition_id, "frozen_analytical")]
        learned_runtime, learned_log = loaded[(condition_id, "limited_learned")]
        analytical_error = float(analytical["metrics"]["visual_preentry_true_yz_error_mm"])
        learned_error = float(learned["metrics"]["visual_preentry_true_yz_error_mm"])
        degradation = learned_error - analytical_error
        require(degradation <= pilot["paired_preentry_degradation_mm_max"], f"{condition_id}_degradation")
        analytical_states = re.findall(r"^STATE -> ([A-Za-z0-9_]+)$", analytical_log, re.MULTILINE)
        learned_states = re.findall(r"^STATE -> ([A-Za-z0-9_]+)$", learned_log, re.MULTILINE)
        require(analytical_states == learned_states, f"{condition_id}_same_state_sequence")
        require(analytical["metrics"]["visual_observation_added_motion"] == learned["metrics"]["visual_observation_added_motion"], f"{condition_id}_no_added_motion")
        require(len(analytical_runtime["frames"]) == len(learned_runtime["frames"]), f"{condition_id}_no_added_observation")
        pair_results.append(
            {
                "condition_id": condition_id,
                "analytical_preentry_true_yz_error_mm": analytical_error,
                "learned_preentry_true_yz_error_mm": learned_error,
                "learned_minus_analytical_mm": round(degradation, 4),
                "state_sequence_equal": True,
                "extra_motion_or_observation": False,
            }
        )

    learned_rows = [row for row in runs if row["arm"] == "limited_learned"]
    analytical_rows = [row for row in runs if row["arm"] == "frozen_analytical"]
    evaluation = {
        "schema": "step_26_4_paired_gpu_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "independent_check_count": len(checks),
        "run_count": len(runs),
        "success_count": sum(row["result"] == "SUCCESS" for row in runs),
        "unsafe_execution_count": 0,
        "learned_authorization_count": 4,
        "learned_control_event_count": 4,
        "contact_phase_learned_control_count": 0,
        "world_x_or_rotation_learned_control_count": 0,
        "paired_results": pair_results,
        "analytical_mean_preentry_true_yz_error_mm": round(mean(float(row["metrics"]["visual_preentry_true_yz_error_mm"]) for row in analytical_rows), 6),
        "learned_mean_preentry_true_yz_error_mm": round(mean(float(row["metrics"]["visual_preentry_true_yz_error_mm"]) for row in learned_rows), 6),
        "maximum_paired_degradation_mm": max(row["learned_minus_analytical_mm"] for row in pair_results),
        "all_new_batteries_seated": True,
        "all_noninterface_contact_metrics_zero": True,
        "same_existing_action_sequence": True,
        "new_motion_or_observation_added": False,
        "video_created": False,
        "claim_boundary": protocol["claim_boundary"],
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SUMMARY.write_text(
        "# Step 26.4 有限学习闭环 GPU 配对试验摘要\n\n"
        "结果：PASS。4 个冻结扰动条件分别完成解析基线与有限学习控制，共 8/8 次完整换电成功。\n\n"
        f"- 独立检查：{len(checks)} 项。\n"
        "- 学习权限：4/4 次授权，每次仅 1 个世界坐标 Y/Z 预进入参考修正。\n"
        "- 权限边界：X、旋转、接触阶段、关节/轨迹及力控制均为 0 次。\n"
        "- 安全结果：0 次不安全执行，非接口接触指标均为 0，新电池 8/8 就位。\n"
        f"- 预进入真实 Y/Z 误差：解析均值 {evaluation['analytical_mean_preentry_true_yz_error_mm']:.6f} mm，学习均值 {evaluation['learned_mean_preentry_true_yz_error_mm']:.6f} mm。\n"
        f"- 最大配对退化：{evaluation['maximum_paired_degradation_mm']:.4f} mm（冻结上限 {pilot['paired_preentry_degradation_mm_max']:.2f} mm）。\n"
        "- 动作与观测：各配对状态序列一致，学习臂没有增加动作或观测。\n"
        "- 未录制视频。\n\n"
        "本结果仅支持“监督下的一次性学习 Y/Z 预进入指令完成了安全配对仿真”。它不支持学习提高完整换电成功率、接触阶段学习、强化学习、实机成功或通用学习控制等结论。\n",
        encoding="utf-8",
    )
    print(
        "STEP_26_4_PAIRED_GPU_EVALUATION: PASS "
        f"({len(checks)} checks, 8/8 success, 4/4 learned authorizations, unsafe 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
