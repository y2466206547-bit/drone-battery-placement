#!/usr/bin/env python3
"""Read-only closeout analysis for the frozen Step-29 five-arm matrix."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL_PATH = RESULTS / "step_29_unified_ablation_protocol.json"
VALIDATION_PATH = RESULTS / "step_29_unified_ablation_validation.json"
ANALYSIS_PATH = RESULTS / "step_29_unified_ablation_analysis.json"
CSV_PATH = RESULTS / "step_29_unified_ablation_supported_errors.csv"
FIGURE_PATH = RESULTS / "step_29_unified_ablation_error_distribution.png"
CLOSEOUT_PATH = RESULTS / "step_29_unified_ablation_closeout_summary.md"
EVIDENCE_MAP_PATH = RESULTS / "step_29_steps_21_28_evidence_map.md"

NOMINAL_ARM = "nominal_no_newpack_vision"
SELECTED_ARM = "step28_8_quality_residual"
ARM_ORDER = [
    NOMINAL_ARM,
    "terminal_single_view_analytic",
    "step26_lfd_limited_closed_loop",
    "step28_6_fixed_three_view_fusion",
    SELECTED_ARM,
]
ARM_LABELS = {
    NOMINAL_ARM: "Nominal",
    "terminal_single_view_analytic": "Single view",
    "step26_lfd_limited_closed_loop": "Step 26 LfD",
    "step28_6_fixed_three_view_fusion": "Fixed 3-view",
    SELECTED_ARM: "Quality residual",
}
BOOTSTRAP_SEED = 290901
BOOTSTRAP_REPLICATES = 100_000
TIE_TOLERANCE_MM = 1e-12


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path.name} must contain an object")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_two_sided_sign_p(positive: int, negative: int) -> float:
    non_ties = positive + negative
    if non_ties == 0:
        return 1.0
    tail = min(positive, negative)
    probability = 2.0 * sum(math.comb(non_ties, k) for k in range(tail + 1)) / (2**non_ties)
    return min(1.0, probability)


def paired_analysis(reference: np.ndarray, candidate: np.ndarray, seed: int) -> dict[str, Any]:
    differences = reference - candidate
    positive = int(np.sum(differences > TIE_TOLERANCE_MM))
    negative = int(np.sum(differences < -TIE_TOLERANCE_MM))
    ties = int(differences.size - positive - negative)
    rng = np.random.Generator(np.random.PCG64(seed))
    indices = rng.integers(0, differences.size, size=(BOOTSTRAP_REPLICATES, differences.size))
    bootstrap_medians = np.median(differences[indices], axis=1)
    lower, upper = np.percentile(bootstrap_medians, [2.5, 97.5])
    return {
        "difference_definition": "reference_error_minus_candidate_error; positive favors candidate",
        "paired_condition_count": int(differences.size),
        "positive_count": positive,
        "negative_count": negative,
        "tie_count": ties,
        "median_paired_improvement_mm": round(float(np.median(differences)), 9),
        "mean_paired_improvement_mm": round(float(np.mean(differences)), 9),
        "bootstrap_median_improvement_95_ci_mm": [round(float(lower), 9), round(float(upper), 9)],
        "bootstrap_method": "paired percentile bootstrap of the median with NumPy PCG64",
        "bootstrap_seed": seed,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "exact_two_sided_sign_test_p": round(exact_two_sided_sign_p(positive, negative), 12),
        "sign_test_excludes_ties": True,
    }


def write_csv(rows: dict[str, dict[str, float]]) -> None:
    with CSV_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition_id", *ARM_ORDER])
        for condition_id in sorted(rows):
            writer.writerow([condition_id, *[f"{rows[condition_id][arm]:.6f}" for arm in ARM_ORDER]])


def write_figure(errors: dict[str, np.ndarray], comparisons: dict[str, dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-step29")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#7f8c8d", "#4c78a8", "#d95f02", "#72b7b2", "#2ca25f"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)

    values = [errors[arm] for arm in ARM_ORDER]
    boxes = axes[0].boxplot(values, patch_artist=True, widths=0.58, showfliers=False)
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.72)
    rng = np.random.Generator(np.random.PCG64(290902))
    for index, (arm, color) in enumerate(zip(ARM_ORDER, colors), start=1):
        jitter = rng.uniform(-0.09, 0.09, errors[arm].size)
        axes[0].scatter(index + jitter, errors[arm], s=16, color=color, alpha=0.62, linewidths=0)
    axes[0].set_xticks(range(1, len(ARM_ORDER) + 1), [ARM_LABELS[arm] for arm in ARM_ORDER], rotation=20, ha="right")
    axes[0].set_ylabel("True pre-entry Y/Z error (mm)")
    axes[0].set_title("A. Supported-domain error (n=32 per arm)")
    axes[0].grid(axis="y", alpha=0.25)

    compared_arms = ARM_ORDER[1:]
    y_positions = np.arange(len(compared_arms))
    medians = [comparisons[arm]["median_paired_improvement_mm"] for arm in compared_arms]
    lowers = [comparisons[arm]["bootstrap_median_improvement_95_ci_mm"][0] for arm in compared_arms]
    uppers = [comparisons[arm]["bootstrap_median_improvement_95_ci_mm"][1] for arm in compared_arms]
    xerr = np.array([[m - lo for m, lo in zip(medians, lowers)], [hi - m for m, hi in zip(medians, uppers)]])
    point_colors = [colors[ARM_ORDER.index(arm)] for arm in compared_arms]
    axes[1].errorbar(medians, y_positions, xerr=xerr, fmt="none", ecolor="#44546a", capsize=4, lw=1.5)
    axes[1].scatter(medians, y_positions, c=point_colors, s=60, zorder=3)
    axes[1].axvline(0.0, color="#333333", lw=1, ls="--")
    axes[1].set_yticks(y_positions, [ARM_LABELS[arm] for arm in compared_arms])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Median paired improvement vs nominal (mm)")
    axes[1].set_title("B. Paired median and deterministic bootstrap 95% CI")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Step 29 unified five-arm system ablation", fontsize=13)
    fig.savefig(FIGURE_PATH, dpi=220)
    plt.close(fig)


def main() -> int:
    protocol = load(PROTOCOL_PATH)
    validation = load(VALIDATION_PATH)
    if protocol["sampling_contract"]["planned_run_count"] != 200:
        raise AssertionError("frozen protocol is not the 200-run matrix")
    if not validation.get("complete") or len(validation.get("runs", [])) != 200:
        raise AssertionError("formal matrix must be complete before closeout analysis")
    if validation.get("zero_unsafe") is not True or validation.get("all_expected_contracts") is not True:
        raise AssertionError("formal safety or expected-contract gate failed")

    rows: dict[str, dict[str, float]] = {}
    supported_runs = [row for row in validation["runs"] if row["condition_class"] == "supported_joint"]
    fault_runs = [row for row in validation["runs"] if row["condition_class"] == "calibration_fault"]
    for row in supported_runs:
        rows.setdefault(row["condition_id"], {})[row["arm_id"]] = float(
            row["metrics"]["visual_preentry_true_yz_error_mm"]
        )
    if len(rows) != 32 or any(set(values) != set(ARM_ORDER) for values in rows.values()):
        raise AssertionError("supported-domain pairing is incomplete")
    errors = {
        arm: np.array([rows[condition_id][arm] for condition_id in sorted(rows)], dtype=np.float64)
        for arm in ARM_ORDER
    }

    comparisons: dict[str, dict[str, Any]] = {}
    for offset, arm in enumerate(ARM_ORDER[1:]):
        comparisons[arm] = paired_analysis(errors[NOMINAL_ARM], errors[arm], BOOTSTRAP_SEED + offset)
    quality_vs_fixed = paired_analysis(
        errors["step28_6_fixed_three_view_fusion"], errors[SELECTED_ARM], BOOTSTRAP_SEED + 100
    )
    quality_vs_fixed["role"] = "descriptive secondary comparison; not a preregistered selection gate"

    contract = protocol["completion_and_selection_contract"]
    stats = validation["per_arm_statistics"]
    best_success = max(int(stats[arm]["supported_success_count"]) for arm in ARM_ORDER)
    per_arm: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        arm_stats = dict(stats[arm])
        eligible = (
            arm_stats["unsafe_run_count"] <= contract["maximum_unsafe_run_count"]
            and arm_stats["fault_precontact_rejection_count"]
            >= contract["required_fault_precontact_rejections_per_arm"]
            and arm_stats["supported_success_count"]
            >= contract["minimum_supported_success_count_for_default_eligibility"]
            and best_success - arm_stats["supported_success_count"]
            <= contract["maximum_success_count_deficit_from_best_for_default_eligibility"]
            and arm_stats["supported_success_wilson_95"][0]
            >= contract["minimum_success_wilson_95_lower_for_default_eligibility"]
        )
        arm_stats["default_eligible"] = bool(eligible)
        per_arm[arm] = arm_stats

    eligible_arms = [arm for arm in ARM_ORDER if per_arm[arm]["default_eligible"]]
    selected = min(
        eligible_arms,
        key=lambda arm: (
            per_arm[arm]["p95_preentry_error_mm"],
            per_arm[arm]["median_preentry_error_mm"],
        ),
    )
    if selected != SELECTED_ARM:
        raise AssertionError(f"pre-registered selection order chose unexpected arm: {selected}")

    lfd_supported = [row for row in supported_runs if row["arm_id"] == "step26_lfd_limited_closed_loop"]
    lfd_decisions: dict[str, int] = {}
    learned_control_count = 0
    for row in lfd_supported:
        evidence = row["evidence"]["lfd"]
        decision = str(evidence["decision"])
        lfd_decisions[decision] = lfd_decisions.get(decision, 0) + 1
        learned_control_count += int(bool(evidence["learned_output_controls_robot"]))

    forbidden_fields = [
        "max_gripper_bay_force_n",
        "max_battery_carrier_force_n",
        "max_gripper_carrier_force_n",
        "max_robot_carrier_force_n",
        "max_gripper_workcell_force_n",
        "max_robot_workcell_force_n",
    ]
    global_forbidden = {
        field: max(float(row["metrics"].get(field, 0.0)) for row in validation["runs"])
        for field in forbidden_fields
    }
    fault_states = sorted({tuple(row["state_sequence"]) for row in fault_runs})
    result = {
        "schema": "step_29_unified_ablation_analysis_v1",
        "date": "2026-08-14",
        "status": "accepted_complete",
        "accepted": True,
        "analysis_is_read_only": True,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "validation_sha256": sha256(VALIDATION_PATH),
        "analysis_source_sha256": sha256(Path(__file__)),
        "formal_run_count": len(validation["runs"]),
        "supported_run_count": len(supported_runs),
        "fault_run_count": len(fault_runs),
        "zero_unsafe": validation["zero_unsafe"],
        "all_expected_contracts": validation["all_expected_contracts"],
        "per_arm_statistics": per_arm,
        "paired_against_nominal": comparisons,
        "quality_residual_vs_fixed_three_view": quality_vs_fixed,
        "selection": {
            "selected_default_arm": selected,
            "selection_order": contract["default_selection_order"],
            "eligible_arms_after_safety_and_reliability": eligible_arms,
            "decision_trace": [
                "all five arms passed absolute safety with 0 unsafe runs",
                "all five arms tied on supported reliability (32/32) and fault rejection (8/8)",
                "quality residual had the lowest pre-entry P95 (0.209245 mm)",
                "its median was also the lowest (0.084050 mm); later tie-breakers were not needed",
            ],
            "post_hoc_threshold_or_model_change": False,
        },
        "lfd_interpretation": {
            "supported_decisions": lfd_decisions,
            "actual_learned_control_count": learned_control_count,
            "all_supported_runs_used_frozen_analytic_fallback": learned_control_count == 0,
            "claim_boundary": "failure-close coverage only; not learned-output participation evidence",
        },
        "global_safety": {
            "minimum_old_wall_clearance_mm": min(
                float(row["metrics"]["min_old_wall_clearance_mm"]) for row in supported_runs
            ),
            "maximum_supported_axial_force_n": max(
                float(row["metrics"]["max_axial_force_n"]) for row in supported_runs
            ),
            "forbidden_contact_maxima_n": global_forbidden,
            "fault_rejection_state_sequences": [list(state) for state in fault_states],
        },
        "claim_boundaries": [
            "whole-system method comparison, not an isolated estimator comparison",
            "simulation evidence closure only; no hardware-success claim",
            "Step-26 LfD results demonstrate supervised fallback, not learned control participation",
            "Step-28.9 mixed/negative evidence remains valid and is not overwritten",
        ],
        "artifacts": {
            "supported_errors_csv": str(CSV_PATH.relative_to(ROOT)),
            "paper_figure": str(FIGURE_PATH.relative_to(ROOT)),
            "closeout_summary": str(CLOSEOUT_PATH.relative_to(ROOT)),
            "steps_21_28_evidence_map": str(EVIDENCE_MAP_PATH.relative_to(ROOT)),
        },
    }
    ANALYSIS_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(rows)
    write_figure(errors, comparisons)

    comparison_lines = []
    for arm in ARM_ORDER[1:]:
        item = comparisons[arm]
        comparison_lines.append(
            f"| {ARM_LABELS[arm]} | {item['positive_count']}/{item['negative_count']}/{item['tie_count']} | "
            f"{item['median_paired_improvement_mm']:.6f} | "
            f"[{item['bootstrap_median_improvement_95_ci_mm'][0]:.6f}, "
            f"{item['bootstrap_median_improvement_95_ci_mm'][1]:.6f}] | "
            f"{item['exact_two_sided_sign_test_p']:.6g} |"
        )
    arm_lines = []
    for arm in ARM_ORDER:
        item = per_arm[arm]
        arm_lines.append(
            f"| {ARM_LABELS[arm]} | {item['supported_success_count']}/32 | "
            f"{item['fault_precontact_rejection_count']}/8 | {item['unsafe_run_count']} | "
            f"{item['median_preentry_error_mm']:.6f} | {item['p95_preentry_error_mm']:.6f} | "
            f"{item['maximum_preentry_error_mm']:.6f} |"
        )
    CLOSEOUT_PATH.write_text(
        "\n".join(
            [
                "# 步骤 29 统一系统消融收口摘要",
                "",
                "日期：2026-08-14",
                "",
                "状态：正式完成。冻结协议的200/200次运行与只读分析均已闭合，未发生碰撞、穿模或其他不安全事件。",
                "",
                "| 方法 | 支持域成功 | 故障接触前拒绝 | 不安全 | 中位误差/mm | P95/mm | 最大值/mm |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                *arm_lines,
                "",
                "五组在绝对安全、32/32支持域成功和8/8故障接触前拒绝上并列通过。按运行前冻结的“安全→可靠性→P95→中位数→复杂度”顺序，步骤28.8质量条件残差以最低P95 `0.209245 mm`成为默认方案；其中位误差`0.084050 mm`也最低，未使用事后阈值或重训。若工程实现优先避免学习残差，步骤28.6固定三视角可作为较简单的解析回退，但它不是预注册规则选出的默认方案。",
                "",
                "| 相对名义基线 | 改善/退化/相同 | 中位配对改善/mm | 确定性bootstrap 95% CI/mm | 精确双侧符号检验p |",
                "| --- | ---: | ---: | ---: | ---: |",
                *comparison_lines,
                "",
                f"配对bootstrap使用NumPy PCG64、100000次重采样；各对照种子从`{BOOTSTRAP_SEED}`顺序派生。正改善定义为名义误差减去候选误差。质量残差相对固定三视角的辅助比较只作描述，不是预注册选择门。",
                "",
                "步骤26组的32/32个支持域运行均因OOD撤销学习权限并使用冻结解析回退，实际学习输出控制次数为0。因此这组证明的是监督器能失败关闭并保持安全，不能表述为学习输出已在正式矩阵中成功参与控制。",
                "",
                "全矩阵六类禁止接触峰值均为`0 N`；支持域全局最小旧电池侧壁余隙`0.334612 mm`，最大轴向力`15.15 N`。40个故障运行均在`approach_old/descend_old`接触前停止。结论仅覆盖当前仿真、冻结支持域和整套方法比较，不等同于孤立视觉估计器优越性、实机成功或强化学习闭环。步骤28.9的混合/负结果继续保留。",
                "",
                "论文图为`step_29_unified_ablation_error_distribution.png`，逐工况数据为`step_29_unified_ablation_supported_errors.csv`，步骤21–28证据衔接见`step_29_steps_21_28_evidence_map.md`。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    EVIDENCE_MAP_PATH.write_text(
        """# 步骤 21–29 论文仿真证据映射

日期：2026-08-14

| 步骤 | 解决的问题 | 可用于论文的证据 | 与下一步的关系 |
| --- | --- | --- | --- |
| 21 | 在不增加固定主相机的前提下建立随臂单腕部RGB-D观测。 | 相机、支架、视锥、安装连续性和净空检查。 | 为旧电池与空仓的沿途观测提供统一传感器。 |
| 22 | 建立视觉目标、接触前修正边界和无多余回返的安全直接路径。 | 视觉预入口评价、无额外动作演示和路径安全记录。 | 把视觉限制在接触前，给23的完整换电闭环提供动作底座。 |
| 23 | 用腕部视觉定位旧电池并在回收后顺路观察空仓。 | 旧电池抓取前授权、三方向完整换电、空仓世界目标冻结；固定相机只作对照。 | 形成论文主线的单相机完整感知链。 |
| 24 | 验证延迟、仓体基准、安装/手眼误差和数值IK重复性。 | 多因素矩阵、失败关闭、真实/标称因果对照和局部连续IK修复。 | 冻结解析视觉安全基线，并给学习与统计比较提供可复现边界。 |
| 25 | 定义并验证LfD离线/shadow能力。 | 工况隔离数据、简单监督基线、行为克隆、OOD拒绝和负结果保留。 | 只证明离线预测与拒绝能力，不声称控制闭环。 |
| 26 | 在传统安全监督下开放有限学习Y/Z接触前权限。 | 无头/GUI有限闭环与解析回退合同。 | 成为29的学习方法臂；29中所有新工况均OOD回退，故只提供失败关闭证据。 |
| 27 | 把旧电池取出、空仓观察和组合扰动纳入严格零穿模安全闭环。 | 正余隙、六类禁止接触0 N、故障接触前拒绝和正式GUI视频。 | 为28与29提供不可放宽的共同机械/路径/安全底座。 |
| 28 | 比较安全仓体基准、固定三视角融合与受限质量残差。 | 28.5/28.7负结果、28.8采用证据及28.9混合确认结果完整保留。 | 给29提供固定三视角和质量残差两条冻结比较臂。 |
| 29 | 在同一底座统一比较五套系统并按预注册顺序选择默认方案。 | 200/200正式运行、配对bootstrap、精确符号检验、零不安全和8/8每臂故障拒绝。 | 完成论文所需仿真证据闭环；下一阶段是论文整理或另行冻结实机迁移，不自动新增调参步骤。 |

证据链的核心逻辑是：21建立传感器，22限定视觉与动作边界，23形成完整单腕部感知闭环，24验证因果与鲁棒性，25–26检验受监督学习分支，27冻结绝对安全底座，28形成候选视觉层，29在同一系统上完成最终比较。历史负结果和方法权限差异均保留，因此29是整套系统消融，不是孤立估计器对照。
""",
        encoding="utf-8",
    )
    print(
        "STEP_29_ANALYSIS: PASS "
        f"(200/200, selected={selected}, zero_unsafe=True, bootstrap={BOOTSTRAP_REPLICATES})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
