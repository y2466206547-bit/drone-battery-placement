#!/usr/bin/env python3
"""Independently evaluate the sealed Step-26.5 GUI paired confirmation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_1_limited_closed_loop_protocol import (
    CURRENT_CONTROLLER_FINAL_NORM_MAX_MM,
    LEARNED_EXPERT_DISAGREEMENT_MAX_MM,
    LEARNED_FRAME_RESIDUAL_MAX_MM,
    LEARNED_NORM_MAX_MM,
    LEARNED_SINGLE_AXIS_MAX_MM,
    MINIMUM_CONSENSUS_FRAMES,
)
from steps.experiments.step_26_2_limited_preentry_arbiter import arbitrate_limited_preentry
from steps.experiments.step_26_5_gui_consistency_protocol import CONFIRMATORY_CONDITIONS
from tools.step_26_3_runtime_limited_control import infer_runtime_records, load_frozen_limited_model

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_5_geometry_feature_protocol.json"
SEAL = RESULTS / "step_26_5_gui_confirmatory_seal.json"
MANIFEST = RESULTS / "step_26_5_gui_confirmatory_run_manifest.json"
MODEL = RESULTS / "step_26_5_geometry_behavior_cloning_model.json"
CONTROLLER = ROOT / "pick_place_ik.py"
ADAPTER = ROOT / "tools/step_26_3_runtime_limited_control.py"
RUNNER = ROOT / "tools/run_step_26_5_gui_paired_confirmation.py"
OUTPUT = RESULTS / "step_26_5_gui_confirmatory_evaluation.json"
SUMMARY = RESULTS / "step_26_5_gui_confirmatory_summary.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def close_list(left: list[float], right: list[float], tolerance: float = 1e-9) -> bool:
    return len(left) == len(right) and all(
        abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right)
    )


def main() -> int:
    if OUTPUT.exists() or SUMMARY.exists():
        raise FileExistsError("Refusing to overwrite Step-26.5 confirmation evaluation")
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    protocol = load_json(PROTOCOL)
    seal = load_json(SEAL)
    manifest = load_json(MANIFEST)
    model = load_frozen_limited_model(MODEL)
    expected = {row["condition_id"]: row for row in CONFIRMATORY_CONDITIONS}
    runs = manifest["runs"]
    require(seal["status"] == "sealed_before_new_gui_confirmation", "seal_status")
    require(seal["new_confirmation_opened"] is False, "seal_precedes_opening")
    require(seal["confirmation_conditions"] == [dict(row) for row in CONFIRMATORY_CONDITIONS], "seal_condition_matrix")
    require(seal["hashes"]["protocol"] == sha256(PROTOCOL), "sealed_protocol_hash")
    require(seal["hashes"]["model"] == sha256(MODEL), "sealed_model_hash")
    require(seal["hashes"]["controller"] == sha256(CONTROLLER), "sealed_controller_hash")
    require(seal["hashes"]["runtime_adapter"] == sha256(ADAPTER), "sealed_adapter_hash")
    require(seal["hashes"]["runner"] == sha256(RUNNER), "sealed_runner_hash")
    require(manifest["schema"] == "step_26_5_gui_confirmation_run_manifest_v1", "manifest_schema")
    require(manifest["complete"], "manifest_complete")
    require(manifest["planned_run_count"] == len(runs) == 8, "eight_runs")
    require(manifest["headless"] is False and manifest["normal_speed_step_delay_s"] == 0.0, "normal_speed_gui")
    require(manifest["protocol_sha256"] == sha256(PROTOCOL), "manifest_protocol_hash")
    require(manifest["model_sha256"] == sha256(MODEL), "manifest_model_hash")
    require(manifest["controller_sha256"] == sha256(CONTROLLER), "manifest_controller_hash")
    require(manifest["runtime_adapter_sha256"] == sha256(ADAPTER), "manifest_adapter_hash")
    require(manifest["runner_sha256"] == sha256(RUNNER), "manifest_runner_hash")
    require(not manifest["video_created"], "no_video")

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    evidence: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    minimum_camera_clearance = float("inf")
    minimum_visible_clearance = float("inf")
    for index, row in enumerate(runs, start=1):
        prefix = f"run_{index}"
        condition_id = row["condition_id"]
        arm = row["arm"]
        require(condition_id in expected, f"{prefix}_condition")
        require(arm in {"frozen_analytical", "limited_learned"}, f"{prefix}_arm")
        require(row["seed"] == expected[condition_id]["seed"], f"{prefix}_seed")
        require(close_list(row["bay_body_translation_error_mm"], expected[condition_id]["bay_body_translation_error_mm"]), f"{prefix}_perturbation")
        require(row["return_code"] == 0 and not row["timed_out"], f"{prefix}_process")
        require(row["result"] == "SUCCESS" and row["runtime_present"], f"{prefix}_success")
        require(not row["unsafe_text_detected"], f"{prefix}_unsafe_text_absent")
        output_dir = ROOT / row["output_directory"]
        runtime_path = output_dir / "step_26_runtime.json"
        log_path = output_dir / "run.log"
        require(runtime_path.is_file() and log_path.is_file(), f"{prefix}_evidence")
        runtime = load_json(runtime_path)
        log = log_path.read_text(encoding="utf-8", errors="replace")
        application = runtime["visual_preentry_application"]
        metrics = row["metrics"]
        require(application["accepted"] and application["applied_to_contact_free_preentry_control"], f"{prefix}_analytical_accept")
        require(application["disabled_before_force_insert"], f"{prefix}_visual_disabled_before_contact")
        require(metrics["visual_preentry_executed"] == 1, f"{prefix}_visual_executed")
        require(float(metrics["visual_preentry_true_yz_error_mm"]) <= 0.40, f"{prefix}_preentry_error")
        require(metrics["new_battery_seated"] == 1, f"{prefix}_new_battery_seated")
        require(float(metrics["max_lateral_force_n"]) == 0.0, f"{prefix}_insertion_lateral_force_zero")
        for metric in (
            "max_gripper_bay_force_n",
            "max_battery_carrier_force_n",
            "max_gripper_carrier_force_n",
            "max_robot_carrier_force_n",
        ):
            require(float(metrics[metric]) == 0.0, f"{prefix}_{metric}_zero")
        require(float(metrics["min_new_clearance_mm"]) > 0.0, f"{prefix}_new_clearance_positive")
        camera_match = re.search(r"Camera/platform swept clearance: min=([-0-9.]+) mm, required=([-0-9.]+)", log)
        visible_match = re.search(r"Visible robot/gripper platform clearance across the complete task: min=([-0-9.]+) mm, required=([-0-9.]+)", log)
        require(camera_match is not None and float(camera_match.group(1)) >= float(camera_match.group(2)), f"{prefix}_camera_clearance")
        require(visible_match is not None and float(visible_match.group(1)) >= float(visible_match.group(2)), f"{prefix}_visible_clearance")
        minimum_camera_clearance = min(minimum_camera_clearance, float(camera_match.group(1)))
        minimum_visible_clearance = min(minimum_visible_clearance, float(visible_match.group(1)))
        require(not re.search(r"Unsafe .*contact|geometrically crossed|penetrat(?:e|ion)", log, re.IGNORECASE), f"{prefix}_no_penetration")
        states = re.findall(r"^STATE -> ([A-Za-z0-9_]+)$", log, re.MULTILINE)
        require(bool(states) and "force_insert_new" in states, f"{prefix}_state_sequence")

        learned = application.get("step_26_limited_learned_control")
        if arm == "frozen_analytical":
            require(learned is None and row.get("arbitration") is None, f"{prefix}_learned_absent")
        else:
            require(isinstance(learned, dict) and learned == row["arbitration"], f"{prefix}_learned_record")
            recomputed_inferences = infer_runtime_records(model, runtime["frames"])
            recomputed = arbitrate_limited_preentry(
                analytical_accepted=bool(application["accepted"]),
                analytical_correction_yz_mm=application["aggregated_correction_yz_mm"],
                consensus_inlier_sequence_ids=application["consensus_inlier_sequence_ids"],
                frame_inferences=recomputed_inferences,
                integration_enabled=True,
            )
            for key in (
                "schema", "decision", "reason", "fallback",
                "learned_authority_granted", "learned_control_event_count",
                "eligible_consensus_frame_count", "candidate_learned_correction_yz_mm",
                "effective_preentry_correction_yz_mm",
                "maximum_learned_frame_residual_mm",
                "integration_enabled", "learned_control_applied_yz_mm",
                "learned_output_controls_robot", "world_x_control_mm",
                "rotation_control", "contact_phase_control",
            ):
                require(recomputed[key] == learned[key], f"{prefix}_recomputed_{key}")
            # The controller stores the analytical aggregate at four decimal
            # places in its public application record, while arbitration sees
            # the pre-display value.  Recompute from that public record with a
            # 0.1 micrometre tolerance; all model-derived fields remain exact.
            require(
                close_list(
                    recomputed["analytical_correction_yz_mm"],
                    learned["analytical_correction_yz_mm"],
                    tolerance=1e-4,
                ),
                f"{prefix}_recomputed_analytical_correction",
            )
            require(
                abs(
                    float(recomputed["learned_expert_disagreement_mm"])
                    - float(learned["learned_expert_disagreement_mm"])
                )
                <= 1e-4,
                f"{prefix}_recomputed_expert_disagreement",
            )
            require(learned["decision"] == "grant_limited_learned_authority", f"{prefix}_authority")
            require(learned["learned_control_event_count"] == 1, f"{prefix}_one_event")
            require(learned["eligible_consensus_frame_count"] >= MINIMUM_CONSENSUS_FRAMES, f"{prefix}_minimum_frames")
            candidate = [float(value) for value in learned["candidate_learned_correction_yz_mm"]]
            require(max(abs(value) for value in candidate) <= LEARNED_SINGLE_AXIS_MAX_MM, f"{prefix}_axis_limit")
            require(sum(value * value for value in candidate) ** 0.5 <= LEARNED_NORM_MAX_MM, f"{prefix}_norm_limit")
            require(float(learned["maximum_learned_frame_residual_mm"]) <= LEARNED_FRAME_RESIDUAL_MAX_MM, f"{prefix}_frame_residual")
            require(float(learned["learned_expert_disagreement_mm"]) <= LEARNED_EXPERT_DISAGREEMENT_MAX_MM, f"{prefix}_expert_disagreement")
            require(learned["learned_output_controls_robot"] and learned["integration_enabled"], f"{prefix}_actual_control")
            require(float(learned["world_x_control_mm"]) == 0.0 and not learned["rotation_control"] and not learned["contact_phase_control"], f"{prefix}_authority_boundary")
            require(learned["disabled_before_force_insert"], f"{prefix}_learned_disabled_before_contact")
            fused = [float(value) for value in learned["controller_fused_correction_world_m"]]
            require(len(fused) == 3 and fused[0] == 0.0, f"{prefix}_fused_zero_x")
            require(sum((1000.0 * value) ** 2 for value in fused) ** 0.5 <= CURRENT_CONTROLLER_FINAL_NORM_MAX_MM, f"{prefix}_fused_norm")
        grouped.setdefault(condition_id, {})[arm] = row
        evidence[(condition_id, arm)] = (runtime, log)

    require(set(grouped) == set(expected), "condition_set")
    require(all(set(pair) == {"frozen_analytical", "limited_learned"} for pair in grouped.values()), "complete_pairs")
    pair_results = []
    for condition_id in expected:
        analytical = grouped[condition_id]["frozen_analytical"]
        learned = grouped[condition_id]["limited_learned"]
        analytical_runtime, analytical_log = evidence[(condition_id, "frozen_analytical")]
        learned_runtime, learned_log = evidence[(condition_id, "limited_learned")]
        analytical_error = float(analytical["metrics"]["visual_preentry_true_yz_error_mm"])
        learned_error = float(learned["metrics"]["visual_preentry_true_yz_error_mm"])
        degradation = learned_error - analytical_error
        require(degradation <= 0.25, f"{condition_id}_degradation")
        analytical_states = re.findall(r"^STATE -> ([A-Za-z0-9_]+)$", analytical_log, re.MULTILINE)
        learned_states = re.findall(r"^STATE -> ([A-Za-z0-9_]+)$", learned_log, re.MULTILINE)
        require(analytical_states == learned_states, f"{condition_id}_same_states")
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

    analytical_rows = [row for row in runs if row["arm"] == "frozen_analytical"]
    learned_rows = [row for row in runs if row["arm"] == "limited_learned"]
    evaluation = {
        "schema": "step_26_5_gui_confirmatory_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "independent_check_count": len(checks),
        "confirmation_opening_count": 1,
        "run_count": 8,
        "success_count": 8,
        "unsafe_execution_count": 0,
        "learned_authorization_count": 4,
        "learned_control_event_count": 4,
        "contact_phase_learned_control_count": 0,
        "world_x_or_rotation_learned_control_count": 0,
        "paired_results": pair_results,
        "analytical_mean_preentry_true_yz_error_mm": round(mean(float(row["metrics"]["visual_preentry_true_yz_error_mm"]) for row in analytical_rows), 6),
        "learned_mean_preentry_true_yz_error_mm": round(mean(float(row["metrics"]["visual_preentry_true_yz_error_mm"]) for row in learned_rows), 6),
        "maximum_paired_degradation_mm": max(row["learned_minus_analytical_mm"] for row in pair_results),
        "minimum_camera_platform_clearance_mm": minimum_camera_clearance,
        "minimum_visible_robot_platform_clearance_mm": minimum_visible_clearance,
        "all_new_batteries_seated": True,
        "all_noninterface_contact_metrics_zero": True,
        "same_existing_action_sequence": True,
        "new_motion_or_observation_added": False,
        "post_confirmation_training_selection_calibration_threshold_or_control_change": False,
        "video_created": False,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SUMMARY.write_text(
        "# Step 26.5 GUI/无头一致性确认摘要\n\n"
        "结果：PASS。4 个训练前冻结的新 GUI 扰动分别完成解析基线与有限学习控制，共 8/8 次正常速度完整换电成功。\n\n"
        f"- 独立检查：{len(checks)} 项；确认集只开启 1 次，开启后没有训练、选模、校准、调阈值或控制修改。\n"
        "- 学习权限：4/4 次真实授权，每次仅 1 个世界 Y/Z 预进入参考修正；X、旋转和接触阶段权限均为 0。\n"
        f"- 预进入真实 Y/Z 误差：解析均值 {evaluation['analytical_mean_preentry_true_yz_error_mm']:.6f} mm，学习均值 {evaluation['learned_mean_preentry_true_yz_error_mm']:.6f} mm；最大配对退化 {evaluation['maximum_paired_degradation_mm']:.4f} mm。\n"
        f"- 安全：0 次不安全执行；相机/平台最小余隙 {minimum_camera_clearance:.2f} mm，可见机械臂/夹爪平台最小余隙 {minimum_visible_clearance:.2f} mm；非接口接触指标为 0，新电池 8/8 就位。\n"
        "- 动作与观测：每对状态序列一致，学习组没有新增动作或观察；未录制视频。\n\n"
        "该结果把步骤26.4的无头域结论扩展到本次冻结的GUI渲染工况，不支持通用渲染不变性、学习提高成功率、接触学习、强化学习或实物安全等更强结论。\n",
        encoding="utf-8",
    )
    print(
        "STEP_26_5_GUI_CONFIRMATION: PASS "
        f"({len(checks)} checks, 8/8 success, 4/4 authorizations, unsafe 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
