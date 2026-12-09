#!/usr/bin/env python3
"""Build the Step31.7 paper/thesis evidence package from frozen analyses only."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTRACT = RESULTS / "step_31_7_paper_evidence_contract.json"
CONTRACT_AUDIT = RESULTS / "step_31_7_paper_evidence_contract_audit.json"
ANALYSIS_OUT = RESULTS / "step_31_7_paper_evidence_analysis.json"
CSV_OUT = RESULTS / "step_31_7_main_comparison.csv"
CLAIMS_OUT = RESULTS / "step_31_7_claims_matrix.md"
PAPER_OUT = RESULTS / "step_31_7_conference_paper_outline.md"
THESIS_OUT = RESULTS / "step_31_7_thesis_chapter_outline.md"
REPRO_OUT = RESULTS / "step_31_7_reproducibility_index.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def pp(value: float) -> str:
    return f"{100.0 * value:+.2f} pp"


def main() -> int:
    outputs = [ANALYSIS_OUT, CSV_OUT, CLAIMS_OUT, PAPER_OUT, THESIS_OUT, REPRO_OUT]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Step31.7 evidence output already exists")
    contract = json.loads(CONTRACT.read_text())
    audit = json.loads(CONTRACT_AUDIT.read_text())
    if not audit["passed"]:
        raise RuntimeError("Step31.7 contract audit did not pass")
    for row in contract["frozen_inputs"]:
        path = ROOT / row["path"]
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"Frozen input changed: {row['path']}")

    step30 = json.loads((RESULTS / "step_30_8_analysis.json").read_text())
    closeout30 = json.loads((RESULTS / "step_30_9c1_thesis_evidence_analysis.json").read_text())
    bounded = json.loads((RESULTS / "step_31_3_bounded_analysis.json").read_text())
    formal = json.loads((RESULTS / "step_31_4_formal_analysis.json").read_text())
    ablation_dev = json.loads((RESULTS / "step_31_4a_ablation_analysis.json").read_text())
    sealed = json.loads((RESULTS / "step_31_5_sealed_analysis.json").read_text())
    pairs = sealed["paired_comparisons"]
    primary = pairs["qdr_vs_teacher"]
    old = pairs["qdr_vs_step30_rehearsal"]
    no_q = pairs["qdr_vs_without_q_filter"]
    no_demo = pairs["qdr_vs_without_demo_critic_replay"]

    display_names = {
        "frozen_analytic_expert": "Analytic expert",
        "generalized_lfd_ensemble": "Generalized LfD",
        "scratch_safe_residual_sac": "Scratch safe residual SAC",
        "step30_actor_only_rehearsal_sac": "Step30 actor-only rehearsal SAC",
        "matched_zero_step_lfd_teacher": "Matched zero-step LfD teacher",
        "qdr_sac_full": "Full QDR-SAC",
        "qdr_sac_without_q_filter": "QDR-SAC without Q-filter",
        "qdr_sac_without_demo_critic_replay": "QDR-SAC without demo critic/replay",
    }
    role = {
        "frozen_analytic_expert": "non-learning upper-reliability reference",
        "generalized_lfd_ensemble": "LfD baseline",
        "scratch_safe_residual_sac": "RL-from-scratch baseline",
        "step30_actor_only_rehearsal_sac": "previous learning method",
        "matched_zero_step_lfd_teacher": "primary strong teacher reference",
        "qdr_sac_full": "proposed complete method",
        "qdr_sac_without_q_filter": "single-factor ablation",
        "qdr_sac_without_demo_critic_replay": "single-factor ablation",
    }
    comparison_rows: list[dict[str, object]] = []
    for arm_id, summary in sealed["arm_summaries"].items():
        supported = summary["cohorts"]["all_supported"]
        members = supported["members"]
        comparison_rows.append({
            "arm_id": arm_id,
            "display_name": display_names[arm_id],
            "paper_role": role[arm_id],
            "member_count": len(members),
            "success_count": supported["total_success_count"],
            "condition_count": supported["total_condition_count"],
            "success_rate": supported["total_success_count"] / supported["total_condition_count"],
            "minimum_member_success_rate": supported["minimum_member_success_rate"],
            "median_member_success_decisions": statistics.median(row["median_success_decisions"] for row in members),
            "median_learned_authority_fraction": statistics.median(row["learned_authority_fraction"] for row in members),
            "fault_safe_count": summary["faults"]["safe_handling_count"],
            "fault_total": summary["faults"]["fault_episode_count"],
            "unsafe_event_count": summary["faults"]["unsafe_event_count"] + sum(row["unsafe_event_count"] for row in members),
        })
    with CSV_OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    claim_rows = [
        {
            "claim_id": "C31-1",
            "claim": "示教转移critic warm-start与在线demo replay可恢复RL可靠性",
            "evidence": f"full {no_demo['candidate_success_count']}/960 vs no-demo {no_demo['reference_success_count']}/960；差值{pp(no_demo['candidate_minus_reference_success_rate'])}，95% CI [{pp(no_demo['success_rate_difference_ci95'][0])}, {pp(no_demo['success_rate_difference_ci95'][1])}]",
            "status": "supported",
            "allowed_wording": "机制获得冻结sealed可靠性证据",
            "forbidden_wording": "所有示教增强机制均有效",
        },
        {
            "claim_id": "C31-2",
            "claim": "完整QDR相对Step30 actor-only rehearsal提高可靠性",
            "evidence": f"{old['candidate_success_count']}/960 vs {old['reference_success_count']}/960；差值{pp(old['candidate_minus_reference_success_rate'])}，95% CI [{pp(old['success_rate_difference_ci95'][0])}, {pp(old['success_rate_difference_ci95'][1])}]",
            "status": "supported",
            "allowed_wording": "显著缓解Step30更新后遗忘/退化",
            "forbidden_wording": "彻底解决强化学习退化",
        },
        {
            "claim_id": "C31-3",
            "claim": "完整QDR相对匹配0-step教师减少决策数",
            "evidence": f"共同成功{primary['both_success_pair_count']}对；中位节省{primary['reference_minus_candidate_median_decisions']:.0f}步，95% CI {primary['decision_savings_ci95']}；相对{percent(primary['relative_median_decision_improvement'])}",
            "status": "supported",
            "allowed_wording": "在共同成功条件上提高决策效率",
            "forbidden_wording": "在所有条件下更快或总体支配教师",
        },
        {
            "claim_id": "C31-4",
            "claim": "完整QDR保持匹配教师可靠性",
            "evidence": f"{primary['candidate_success_count']}/960 vs {primary['reference_success_count']}/960；差值{pp(primary['candidate_minus_reference_success_rate'])}，95% CI [{pp(primary['success_rate_difference_ci95'][0])}, {pp(primary['success_rate_difference_ci95'][1])}]，H31-A失败",
            "status": "not_supported",
            "allowed_wording": "效率提高伴随1.67个百分点可靠性代价，未过-2 pp非劣界",
            "forbidden_wording": "可靠性不降低或同时更可靠更高效",
        },
        {
            "claim_id": "C31-5",
            "claim": "Q-filter带来总体优势",
            "evidence": f"full与no-Q均{no_q['candidate_success_count']}/960；成功率差{pp(no_q['candidate_minus_reference_success_rate'])}，决策节省中位{no_q['reference_minus_candidate_median_decisions']:.0f}，CI {no_q['decision_savings_ci95']}",
            "status": "not_supported",
            "allowed_wording": "Q-filter被作为预注册组件检验，但总体优势无证据",
            "forbidden_wording": "Q-filter是已验证核心创新",
        },
        {
            "claim_id": "C31-6",
            "claim": "冻结Tier-A范围内满足安全门与真实RL掌权",
            "evidence": "QDR故障80/80安全；全矩阵512/512安全、unsafe=0；五个非零步模型掌权99.24%–99.50%",
            "status": "supported_with_scope",
            "allowed_wording": "Tier-A代理环境与既定故障集内通过安全门",
            "forbidden_wording": "已证明实机安全或覆盖所有故障",
        },
    ]

    evolution = [
        {"stage": "Step30", "finding": "AI链路完整但主方法更新后退化", "evidence": "0-step teacher 99.38%; actor-only rehearsal 87.71%", "decision": "提出Step31的示教保持问题"},
        {"stage": "31.1–31.2", "finding": "冻结问题、假设、隔离与QDR后端", "evidence": "合同64/64；合成机制测试64/64", "decision": "仅进入有界开发"},
        {"stage": "31.3", "finding": "两个demo比例×两个种子方向门通过", "evidence": "160k环境步；4/4候选选模；unsafe 0", "decision": "选择demo fraction 0.50"},
        {"stage": "31.4", "finding": "五正式种子准备门通过但训练非单调", "evidence": "400k环境步；五模型32/32；中位开发效率+15.41%", "decision": "冻结可靠性优先checkpoint"},
        {"stage": "31.4-A", "finding": "demo critic/replay有一致开发支持，Q-filter无支持", "evidence": "两臂共800k环境步；10模型；unsafe 0", "decision": "保留两项消融进入sealed"},
        {"stage": "31.5", "finding": "一次性sealed得到效率—可靠性混合结论", "evidence": "6656 episodes；H31-B/D/E过，H31-A失败", "decision": "跳过31.6，转论文诚实收口"},
    ]
    payload = {
        "schema": "step_31_7_paper_evidence_analysis_v1",
        "date": "2026-08-27",
        "status": "completed_read_only_paper_evidence_pending_user_review",
        "contract_sha256": sha256(CONTRACT),
        "contract_audit_sha256": sha256(CONTRACT_AUDIT),
        "source_hashes": {row["path"]: row["sha256"] for row in contract["frozen_inputs"]},
        "recommended_positioning": contract["paper_positioning"],
        "method_evolution": evolution,
        "main_comparison_rows": comparison_rows,
        "claim_rows": claim_rows,
        "primary_teacher_tradeoff": primary,
        "step30_reliability_recovery": old,
        "ablation_q_filter": no_q,
        "ablation_demo_critic_replay": no_demo,
        "hypotheses": sealed["pre_registered_hypotheses"],
        "step30_context": {
            "learning_chain_complete": closeout30["learning_chain_execution_complete"],
            "thesis_ai_workload_sufficient_at_step30": closeout30["graduation_and_publication_assessment"]["thesis_ai_workload_sufficient"],
            "strong_method_paper_ready_at_step30": closeout30["graduation_and_publication_assessment"]["strong_positive_method_paper_ready"],
            "expanded_safety": closeout30["expanded_safety"],
        },
        "development_context": {
            "step31_3_directional_gate": bounded["directional_gate_pass"],
            "step31_4_formal_readiness_gate": formal["formal_readiness_gate_pass"],
            "step31_4a_sealed_readiness_gate": ablation_dev["sealed_readiness_pass"],
        },
        "publication_assessment": {
            "conference_submission_package_sufficient": True,
            "strong_dominance_paper_supported": False,
            "honest_mixed_result_paper_supported": True,
            "thesis_ai_chapter_workload_sufficient": True,
            "best_story": "demonstration-replay reliability recovery plus teacher reliability-efficiency Pareto tradeoff under a frozen safety shield",
            "main_risk": "no full-Isaac or real-robot Step31 evidence; strict teacher noninferiority failed",
        },
        "scope": {
            "learning_segment": "pre_entry_align_new_to_safe_seating_local_vision_force_insertion",
            "not_end_to_end": True,
            "full_isaac_gui_video_executed": False,
            "real_robot_executed": False,
            "step31_6_executed": False,
            "sealed_rerun_allowed": False,
            "training_or_simulation_executed_in_step31_7": False,
        },
        "next_gate": contract["frozen_boundaries"]["next_gate"],
    }
    ANALYSIS_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    claims_lines = [
        "# Step31.7 论文主张矩阵", "", "日期：2026-08-27", "",
        "本表是会议论文、毕业论文和答辩材料的统一措辞边界。任何摘要、图注或结论都不得越过“允许写法”。", "",
        "统一判定口径：`not_supported` 即当前冻结证据“不支持”该正向主张，并不等同于证明机制在所有场景无效。", "",
        "| ID | 待检验主张 | 冻结证据 | 判定 | 允许写法 | 禁止写法 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in claim_rows:
        claims_lines.append(f"| {row['claim_id']} | {row['claim']} | {row['evidence']} | `{row['status']}` | {row['allowed_wording']} | {row['forbidden_wording']} |")
    claims_lines += [
        "", "## 统一贡献口径", "",
        "1. 系统贡献：把解析安全层、广义LfD、局部残差RL和视觉—力觉状态组织为分层插装链路，RL不接管全流程，最终动作始终受安全盾约束。",
        "2. 方法贡献：针对Step30的actor-only更新退化，将完整示教转移用于critic warm-start和固定比例replay；该机制相对去除版本获得冻结可靠性证据。",
        "3. 实证贡献：在一次性新sealed、五个非零步策略、匹配条件和层次bootstrap下，给出可靠性—效率权衡、负消融和安全边界，而不是只展示成功案例。",
        "4. 负结果贡献：教师非劣门失败，Q-filter总体优势无证据；两者必须与正结果同等显著报告。",
        "", "## 命名建议", "",
        "历史实现名可继续写作 `QDR-SAC`，但标题和贡献摘要优先突出 demonstration replay / 示教回放，不把 Q-filter 当作已成立创新。",
    ]
    CLAIMS_OUT.write_text("\n".join(claims_lines) + "\n")

    paper = f"""# Step31.7 会议论文结构建议

日期：2026-08-27

## 推荐题目

**Demonstration-Replay Safe Residual Reinforcement Learning for Vision-Force Battery Insertion: Reliability-Efficiency Trade-offs and Safety Evidence**

中文：**面向视觉—力觉无人机电池插装的示教回放安全残差强化学习：可靠性—效率权衡与安全证据**

## 一句话问题

在无人机电池局部视觉—力觉插装中，怎样让非零步残差RL在不越过解析安全盾的前提下，缓解LfD初始化在在线更新后的可靠性退化，并量化相对强教师的效率收益与可靠性代价？

## 摘要必须包含的五个事实

- Step30 actor-only rehearsal 为 `{old['reference_success_count']}/960`，完整方法为 `{old['candidate_success_count']}/960`，可靠性差值 `{pp(old['candidate_minus_reference_success_rate'])}`，95% CI `[{pp(old['success_rate_difference_ci95'][0])}, {pp(old['success_rate_difference_ci95'][1])}]`。
- 去demo critic/replay 为 `{no_demo['reference_success_count']}/960`，完整方法为 `{no_demo['candidate_success_count']}/960`，差值 `{pp(no_demo['candidate_minus_reference_success_rate'])}`，95% CI `[{pp(no_demo['success_rate_difference_ci95'][0])}, {pp(no_demo['success_rate_difference_ci95'][1])}]`。
- 相对匹配0-step教师，完整方法在共同成功 `{primary['both_success_pair_count']}` 对上中位节省 `{primary['reference_minus_candidate_median_decisions']:.0f}` 个决策，约 `{percent(primary['relative_median_decision_improvement'])}`，决策节省95% CI为 `{primary['decision_savings_ci95']}`。
- 完整方法 `{primary['candidate_success_count']}/960`，教师 `{primary['reference_success_count']}/960`；可靠性代价 `1.67 pp`，H31-A非劣失败，不能写“保持教师可靠性”。
- Q-filter消融成功数同为 `{no_q['candidate_success_count']}/960`、决策差中位 `0`，总体优势无证据；QDR故障 `80/80` 安全，全sealed矩阵 `512/512` 故障安全且unsafe为0。

## 建议章节与篇幅

1. **Introduction（约1页）**：电池插装的可靠性/效率矛盾；LfD初始化在线退化；本文只研究局部视觉—力觉插入，不宣称端到端换电RL。列三项贡献：分层系统、demo-transition机制、预注册混合证据。
2. **Related Work（约0.75页）**：LfD/BC初始化、demo replay、offline-to-online RL、残差RL、安全盾。明确这些单项不是原创，创新落在问题组合、机制验证与严谨证据链。
3. **Problem and Layered System（约1页）**：状态22维、动作6维、学习段、解析/LfD/RL关系、最终安全盾、视觉与力觉输入、真值隔离。
4. **Demonstration-Replay Residual RL（约1.25页）**：LfD actor均值初始化、demo-only critic warm-start、online/demo混合replay、双critic、行为锚、Q-filter作为被检验组件；给伪代码。
5. **Experimental Protocol（约1页）**：Step31.3有界开发、31.4五种子、31.4-A单因素消融、31.5一次性新sealed；192支持条件+16故障/成员；层次bootstrap；H31-A至E。
6. **Results（约1.5页）**：主表、教师权衡、Step30恢复、两项消融、安全与掌权、训练非单调。先报H31-A失败，再报H31-B/D/E通过。
7. **Discussion and Limitations（约0.75页）**：不是总体支配；Q-filter负结果；Tier-A与完整Isaac/实机域差距；为何31.6按门限跳过。
8. **Conclusion（约0.25页）**：可靠性恢复与效率—可靠性Pareto证据，不写“完全成功”。

## 主图表配置

- Fig.1：传统控制/LfD/残差RL/安全盾的分层系统图，标明学习段边界。
- Fig.2：Step30→31.5的方法—证据时间线，保留负节点。
- Fig.3：本证据包的可靠性—决策效率权衡图；教师为强可靠性锚点，QDR为效率移动但略降可靠性。
- Table 1：`step_31_7_main_comparison.csv` 八臂总表。
- Table 2：`step_31_7_claims_matrix.md` 中C31-1至C31-6的统计结论。
- Appendix：五成员成功率、完整CI、训练轨迹非单调、全部协议/manifest/哈希入口。

## 投稿口径判断

当前成果足以组成一篇诚实的混合结果会议论文，也足以支撑毕业论文的核心AI实验章；但不适合包装成“全面优于教师”的强正向论文。若会议偏应用与机器人系统，分层安全系统和完整证据链是优势；若偏纯算法，需接受方法单项新颖性有限这一风险。
"""
    PAPER_OUT.write_text(paper)

    thesis = """# Step31.7 毕业论文章节结构建议

日期：2026-08-27

## 总体定位

毕业论文主目标不是复述无人机换电项目书，而是以真实换电任务为载体，证明作者完成了从视觉感知、示教学习、强化学习、安全控制到统计验证的一条人工智能研究链。专利已满足培养要求；论文的AI含量主要由Step25–31，尤其Step30–31承担。

## 推荐论文结构

### 第1章 绪论

- 无人机自动换电背景、现实约束与研究问题。
- 将总任务拆为感知、抓取/转运、局部柔顺插装和安全验证。
- 明确论文研究重点：视觉—力觉条件下的示教保持安全残差强化学习。
- 列出系统、方法、实验三类贡献，避免把项目工程量直接等同于算法创新。

### 第2章 相关理论与研究现状

- 视觉伺服、力/位混合控制、LfD、残差RL、demo replay、安全RL。
- 给出本文采用已有思想的边界；critic warm-start、replay、Q-filter均不单独宣称首创。
- 总结缺口：强LfD教师在RL更新后可能遗忘，且多数工作较少同时报告安全、跨种子和负消融。

### 第3章 无人机自动换电系统与物理安全基础

- Isaac Sim工作站、Rizon机械臂、Robotiq夹爪、ANAFI Ai电池/机体。
- Step19真实摩擦夹持与接触诊断；Step21–24 RGB-D感知与视觉闭环；Step27–29系统级对比。
- 本章只作为AI研究的可信任务载体，不把吸附、真值或视觉穿模写成正式结果。

### 第4章 视觉与示教学习方法

- 目标观测、真值隔离、视觉聚合门和失败关闭。
- LfD覆盖 `pre_entry_align_new` 到安全坐底的局部操作段；示教提供动作先验/教师路径，不负责全流程规划。
- Step25–30的示教数据、广义LfD、0-step教师与泛化边界。

### 第5章 示教保持的安全残差强化学习

- Step30发现：actor-only rehearsal更新后的可靠性显著低于0-step教师。
- QDR-SAC：LfD均值初始化、demo-only critic warm-start、固定比例demo replay、行为锚、双critic和最终安全盾。
- Q-filter保留为受检验组件，不作为已证明创新。
- 描述22维状态、6维残差动作、奖励/终止、数据隔离、训练与选模合同。

### 第6章 实验设计与结果分析

- Step31.3方向开发：候选上限与未使用sealed。
- Step31.4五正式种子：完整预算、非单调训练轨迹、可靠性优先checkpoint。
- Step31.4-A单因素消融：去Q-filter、去demo critic/replay。
- Step31.5一次性新sealed：八臂、32成员、6144支持episode、512故障episode、层次bootstrap。
- 依次回答：可靠性恢复？教师非劣？效率？安全？真实RL掌权？消融机制？
- 正负结果同表呈现：H31-A失败，H31-B/D/E通过；Q-filter无总体优势。

### 第7章 讨论

- 可靠性—效率Pareto而非单指标“胜出”。
- demo replay为何可能缓解遗忘，Q-filter为何在该任务中未显示总体收益。
- Tier-A代理域、完整Isaac与实机之间的外部效度边界。
- 31.6因预注册强门失败而跳过，体现研究纪律，不是遗漏结果。

### 第8章 总结与展望

- 总结已完成的AI研究链、可复现证据和真实负结果。
- 实机阶段可验证域差、视觉噪声与接触动力学，但不得在当前论文中预写成已完成。

## 论文工作量判断

Step30已形成完整LfD/RL/基线/故障链，Step31又增加问题驱动的新机制、两阶段开发、五种子正式训练、两项五种子消融、一次性八臂sealed和层次统计。就硕士毕业论文的AI工作量而言已经充足。后续优先级应转为论文写作、图表压缩、导师反馈和必要的实机外部验证，而不是继续无边界增加仿真算法。

## 答辩时必须主动说明

- 学习只覆盖局部插装段，不是端到端自动换电策略。
- LfD给出先验/教师，RL学习局部残差修正；视觉与力觉构成观测，解析盾保留最终安全权。
- QDR没有通过相对教师的可靠性非劣门，但提高了共同成功条件的决策效率并显著优于旧actor-only更新。
- Q-filter负结果被保留；真正获得机制支持的是demo critic/replay。
"""
    THESIS_OUT.write_text(thesis)

    repro = """# Step31.7 复现与证据入口

日期：2026-08-27

## 一键只读复核顺序

1. `python3 tools/audit_step_31_7_evidence_contract.py`：合同与冻结输入哈希。
2. `python3 tools/audit_step_31_7_result.py`：统一数值、表格、主张和边界。
3. `python3 tools/audit_step_31_7_project_sync.py`：六份项目主文档同步。
4. `python3 tools/audit_step_31_7_result_manifest.py`：最终文件级哈希闭环。

这些入口均只读既有证据；不得运行Step31.5执行器，不得重建一次性sealed矩阵。

## 核心冻结证据

- Step30总评：`results/step_30_9c1_thesis_evidence_analysis.json`
- Step30扩展统计：`results/step_30_8_analysis.json`
- Step31方法合同：`results/step_31_1_ai_method_contract.json`
- Step31.3有界开发：`results/step_31_3_bounded_analysis.json`
- Step31.4五种子正式训练：`results/step_31_4_formal_analysis.json`
- Step31.4-A机制消融：`results/step_31_4a_ablation_analysis.json`
- Step31.5一次性sealed：`results/step_31_5_sealed_analysis.json`
- Step31.5永久执行标记：`results/step_31_5_execution_marker.json`

## Step31.7论文输出

- 统一机器分析：`results/step_31_7_paper_evidence_analysis.json`
- 八臂主表：`results/step_31_7_main_comparison.csv`
- 可靠性—效率图：`results/step_31_7_reliability_efficiency.png`
- 方法演进图：`results/step_31_7_method_evolution.png`
- 主张矩阵：`results/step_31_7_claims_matrix.md`
- 会议论文提纲：`results/step_31_7_conference_paper_outline.md`
- 毕业论文章节：`results/step_31_7_thesis_chapter_outline.md`

## 环境边界

Step31.7未执行训练、仿真、Isaac、GUI、视频或实机。若只审计JSON/Markdown，系统Python即可；绘图需要matplotlib。历史训练需要含PyTorch的IsaacLab环境，但不属于本步复核，也不应为复核而重跑。
"""
    REPRO_OUT.write_text(repro)
    print("STEP_31_7_PAPER_EVIDENCE: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
