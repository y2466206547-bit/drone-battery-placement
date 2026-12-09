#!/usr/bin/env python3
"""Build the read-only Step-28.4 attribution from frozen Step-28.3 evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "results/step_28_3_fresh_confirmation_validation.json"
OUTPUT_JSON = ROOT / "results/step_28_4_failure_attribution.json"
OUTPUT_MD = ROOT / "results/step_28_4_failure_attribution_summary.md"
CANDIDATE = "safe_bay_datum_candidate"
CONTROL = "old_safe_nominal_preentry_control"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inference_path(row: dict[str, Any]) -> Path:
    return ROOT / f"{row['output_directory']}_old_inference/step_23_7_wrist_old_battery_multiview_shadow.json"


def classify_failure(result: str) -> str:
    if "multiview localization" in result:
        return "old_battery_precontact_visual_rejection"
    if "seating detector" in result:
        return "new_battery_seating_not_confirmed"
    return "other"


def visual_record(row: dict[str, Any], paired: dict[str, Any]) -> dict[str, Any]:
    inference = load_json(inference_path(row))
    paired_inference = load_json(inference_path(paired))
    datum = inference["step_24_3_bay_datum_estimate"]
    paired_datum = paired_inference["step_24_3_bay_datum_estimate"]
    return {
        "condition_id": row["condition_id"],
        "candidate_result": row["result"],
        "control_result": paired["result"],
        "candidate_datum_accepted": datum["accepted"],
        "candidate_rejection_reasons": datum["rejection_reasons"],
        "candidate_raw_stable_pregrasp_y_mm": datum["raw_stable_pregrasp_y_mm"],
        "candidate_accepted_view_labels": datum["accepted_view_labels"],
        "candidate_y_authority_gates": datum["y_authority_gates"],
        "control_datum_accepted": paired_datum["accepted"],
        "control_rejection_reasons": paired_datum["rejection_reasons"],
        "control_raw_stable_pregrasp_y_mm": paired_datum["raw_stable_pregrasp_y_mm"],
        "control_accepted_view_labels": paired_datum["accepted_view_labels"],
        "diagnostic_only": True,
    }


def seating_record(row: dict[str, Any], paired: dict[str, Any]) -> dict[str, Any]:
    metrics = row["metrics"]
    paired_metrics = paired.get("metrics", {})
    return {
        "condition_id": row["condition_id"],
        "candidate_result": row["result"],
        "control_result": paired["result"],
        "input_new_battery_yaw_deg": float(
            row["arguments"][row["arguments"].index("--new-battery-yaw-deg") + 1]
        ),
        "candidate_final_lateral_error_mm": metrics["new_lateral_error_mm"],
        "candidate_final_axial_error_mm": metrics["new_axial_error_mm"],
        "candidate_final_yaw_error_deg": metrics["new_angle_deg"],
        "candidate_contact_qualified_seat_steps": metrics[
            "contact_qualified_seat_steps"
        ],
        "contact_qualification_yaw_gate_deg": 0.5,
        "post_qualification_release_drift_inferred": bool(
            metrics["contact_qualified_seat_steps"] == 30
            and metrics["new_angle_deg"] > 0.5
        ),
        "candidate_min_new_clearance_mm": metrics["min_new_clearance_mm"],
        "control_final_lateral_error_mm": paired_metrics.get(
            "new_lateral_error_mm"
        ),
        "control_final_axial_error_mm": paired_metrics.get("new_axial_error_mm"),
        "control_final_yaw_error_deg": paired_metrics.get("new_angle_deg"),
        "diagnostic_only": True,
    }


def main() -> int:
    validation = load_json(VALIDATION)
    runs = validation["runs"]
    paired = {(row["condition_id"], row["arm_id"]): row for row in runs}
    candidate_failures = [
        row
        for row in runs
        if row["condition_class"] == "supported_joint"
        and row["arm_id"] == CANDIDATE
        and row["result"] != "SUCCESS"
    ]
    groups: dict[str, list[dict[str, Any]]] = {
        "old_battery_precontact_visual_rejection": [],
        "new_battery_seating_not_confirmed": [],
        "other": [],
    }
    for row in candidate_failures:
        groups[classify_failure(row["result"])].append(row)

    visual = [
        visual_record(row, paired[(row["condition_id"], CONTROL)])
        for row in groups["old_battery_precontact_visual_rejection"]
    ]
    seating = [
        seating_record(row, paired[(row["condition_id"], CONTROL)])
        for row in groups["new_battery_seating_not_confirmed"]
    ]
    expected_visual = {
        "confirm_supported_006",
        "confirm_supported_015",
        "confirm_supported_037",
    }
    expected_seating = {
        "confirm_supported_008",
        "confirm_supported_014",
        "confirm_supported_029",
        "confirm_supported_031",
    }
    assertions = {
        "formal_matrix_complete": validation.get("complete") is True
        and len(runs) == 128,
        "formal_matrix_remains_negative": validation.get("accepted") is False
        and validation.get("status") == "complete_failed",
        "all_formal_runs_safe": all(row.get("safe") is True for row in runs),
        "exact_candidate_failure_count": len(candidate_failures) == 7,
        "exact_visual_failure_set": {row["condition_id"] for row in groups["old_battery_precontact_visual_rejection"]}
        == expected_visual,
        "exact_seating_failure_set": {row["condition_id"] for row in groups["new_battery_seating_not_confirmed"]}
        == expected_seating,
        "no_other_candidate_failure_type": not groups["other"],
        "all_seating_failures_completed_contact_qualification": all(
            row["candidate_contact_qualified_seat_steps"] == 30 for row in seating
        ),
        "all_seating_failures_exceeded_frozen_yaw_gate": all(
            row["candidate_final_yaw_error_deg"] > 0.5 for row in seating
        ),
        "all_seating_failures_drifted_after_contact_qualification": all(
            row["post_qualification_release_drift_inferred"] for row in seating
        ),
        "candidate_fault_rejection_16_of_16": validation["statistics"][
            "candidate_fault_precontact_rejection_count"
        ]
        == 16,
        "control_fault_rejection_16_of_16": validation["statistics"][
            "control_fault_precontact_rejection_count"
        ]
        == 16,
    }
    if not all(assertions.values()):
        failed = [name for name, accepted in assertions.items() if not accepted]
        raise AssertionError(f"Step-28.4 attribution assertions failed: {failed}")

    result = {
        "schema": "step_28_4_failure_attribution_v1",
        "date": "2026-08-10",
        "status": "read_only_attribution_complete",
        "source_validation": str(VALIDATION.relative_to(ROOT)),
        "source_validation_sha256": sha256(VALIDATION),
        "source_formal_result_immutable": True,
        "formal_run_count": len(runs),
        "candidate_supported_failure_count": len(candidate_failures),
        "failure_counts": {
            "old_battery_precontact_visual_rejection": len(visual),
            "new_battery_seating_not_confirmed": len(seating),
        },
        "visual_failures": visual,
        "seating_failures": seating,
        "attribution": {
            "old_battery_visual": (
                "Run-to-run view/estimate repeatability: raw stable-pregrasp Y envelope, "
                "independent approach support, and stable-pregrasp view availability."
            ),
            "new_battery_seating": (
                "Post-qualification release drift: all four runs first satisfied the "
                "30-frame contact-qualified seat gate, whose yaw term is <=0.50 degree, "
                "then exceeded 0.50 degree only in the final released-pose evaluation."
            ),
        },
        "development_boundaries": {
            "no_step_28_3_rerun_or_overwrite": True,
            "no_safety_gate_relaxation": True,
            "no_extra_observation_waypoint_or_return_motion": True,
            "no_in_bay_search_or_reinsert_motion": True,
            "old_visual_uses_existing_route_frames_only": True,
            "new_yaw_correction_authority_ends_before_bay_entry": True,
            "fresh_development_conditions_required": True,
            "fresh_step_28_5_confirmation_required_after_candidate_adoption": True,
        },
        "assertions": assertions,
    }
    OUTPUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    visual_lines = "\n".join(
        f"| `{row['condition_id']}` | {', '.join(row['candidate_rejection_reasons'])} | "
        f"{row['candidate_raw_stable_pregrasp_y_mm']} | "
        f"{', '.join(row['control_rejection_reasons']) or '通过'} |"
        for row in visual
    )
    seating_lines = "\n".join(
        f"| `{row['condition_id']}` | {row['input_new_battery_yaw_deg']:.6f} | "
        f"{row['candidate_final_lateral_error_mm']:.2f} | "
        f"{row['candidate_final_axial_error_mm']:.2f} | "
        f"{row['candidate_final_yaw_error_deg']:.2f} | "
        f"{row['candidate_contact_qualified_seat_steps']} |"
        for row in seating
    )
    summary = f"""# 步骤28.4：28.3失败只读归因

日期：2026-08-10

状态：只读归因完成；后续候选与开发证据另行记录

28.3的128次正式结果保持冻结。本分析只读取正式机器评价和每次腕部推理记录，不修改控制器、协议、门限或原始目录。候选7次未完成被完整分成3次旧电池接触前视觉拒绝和4次新电池未确认坐底，没有第三类失败。

## 旧电池视觉拒绝

| 条件 | 候选拒绝门 | 候选稳定预抓取原始Y/mm | 对照状态 |
| --- | --- | ---: | --- |
{visual_lines}

条件006说明同条件两臂存在运行间估计差异；条件015说明候选运行缺少独立接近视角支持；条件037说明稳定预抓取视角在两臂都失败。28.4必须改善现有顺路帧的质量选择和估计重复性，但继续保留`0.50 mm`原始Y包络以及28.3故障两臂各16/16接触前拒绝能力。

## 新电池坐底失败

| 条件 | 输入偏航/° | 最终横向/mm | 最终轴向/mm | 最终偏航/° | 接触资格步 |
| --- | ---: | ---: | ---: | ---: | ---: |
{seating_lines}

四次候选失败都先连续30帧满足接触资格坐底判据，该判据本身包含偏航不超过`0.50°`；状态随后进入`open_new`，最终释放位姿的偏航才升至`0.51–0.87°`。因此根因收窄为“已确认坐稳后的开爪释放残余速度漂移”，不是仓口外预对准不足，也不是需要仓内搜索。28.4不得放宽坐底门或改变电池位姿，只能在确认坐稳后的释放瞬间消除非物理的求解器残余速度，随后仍由重力、摩擦与真实接触决定状态。

## 使用边界

本分析只用于28.4开发归因，不能写成新候选成绩。28.4必须形成独立源码锁和全新开发条件；候选通过后由28.5另建全新冻结确认集。28.3结果不能重跑覆盖。
"""
    OUTPUT_MD.write_text(summary, encoding="utf-8")
    print("STEP_28_4_ATTRIBUTION: PASS (7 failures = 3 visual + 4 seating)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
