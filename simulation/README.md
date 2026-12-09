# 无人机自动换电仿真（步骤 0–31）

这是无人机自动换电项目的仿真源码入口，和实机控制、手眼标定、实机 LfD 并列。它包含 Isaac Sim 的完整换电流程，以及用于训练、比较和验证局部插入策略的实验代码。历史候选、正式通过版本和失败反例保留原步骤编号；此目录不是新增实验步骤。

第一次阅读，可以先看完整换电主程序，再按「先看哪个文件」进入想了解的部分。下面的链接用于阅读源码；要执行脚本，请先看下方的校验与运行说明。

| 目录 | 内容 | 先看哪个文件 |
| --- | --- | --- |
| [control/](control/) | 完整换电、数值 IK、物理抓取、碰撞和位置—力混合/导纳控制；早期步骤 0–14 原始快照另见 `history/` | [换电主程序](control/pick_place_ik.py) · [位置—力混合控制阶段](control/steps/stage_06_hybrid_force_position_insertion.py) |
| [vision/](vision/) | 单腕部 RGB-D、标定与时序门、盒口定位、视觉残差；步骤 21–24、28 | [腕部视觉基线](vision/steps/stage_07_eye_in_hand_visual_preentry.py) · [步骤 28.8 采用版本](vision/steps/experiments/step_28_8_quality_residual_preentry_adopted.py) |
| [lfd/](lfd/) | 仿真示教采样、行为克隆、旁路评估、受限学习闭环与泛化；步骤 25–26、30.3–30.4 | [行为克隆训练](lfd/tools/train_step_25_3_behavior_cloning.py) · [泛化 LfD 模型](lfd/steps/step_30_3_generalized_lfd.py) · [训练入口](lfd/tools/train_step_30_3_generalized_lfd.py) |
| [reinforcement_learning/environment/](reinforcement_learning/environment/) | 步骤 30.2：局部插入环境、专家轨迹生成与 Isaac 校准 | [局部插入环境](reinforcement_learning/environment/steps/step_30_2_local_insertion_env.py) · [示教生成](reinforcement_learning/environment/tools/collect_step_30_2_expert_demonstrations.py) |
| [reinforcement_learning/sac/](reinforcement_learning/sac/) | 步骤 30.5–30.6：从零训练 SAC、LfD 初始化、示教回放及评估 | [SAC 实现](reinforcement_learning/sac/steps/step_30_5_safe_residual_sac.py) · [从零训练](reinforcement_learning/sac/tools/train_step_30_5_scratch_sac.py) · [LfD 初始化](reinforcement_learning/sac/steps/step_30_6_lfd_sac_initialization.py) |
| [reinforcement_learning/qdr/](reinforcement_learning/qdr/) | 步骤 31.1–31.5：示教 critic/replay、Q-filter、训练、消融与封存评估代码 | [QDR 实现](reinforcement_learning/qdr/steps/step_31_2_qdr_sac.py) · [封存矩阵结果分析](reinforcement_learning/qdr/tools/analyze_step_31_5_sealed.py) |
| [reinforcement_learning/isaac_integration/](reinforcement_learning/isaac_integration/) | 步骤 30.7：有界视觉—力觉学习输出与完整换电控制的集成 | [完整 Isaac 集成 v9](reinforcement_learning/isaac_integration/steps/step_30_7_visual_force_compliance_integration_v9.py) |
| [validation/](validation/) | 步骤 27、29、30.8–30.9 的安全、系统鲁棒性和统一比较，以及 31.7 只读证据整理 | [五组统一消融协议](validation/protocols/step_29_unified_ablation_protocol.json) · [消融结果分析](validation/tools/analyze_step_29_unified_ablation.py) |
| [asset_tools/](asset_tools/) | 仿真模型转换、资产检查、夹爪展开 URDF 构建 | [Parrot CAD 转换](asset_tools/tools/prepare_parrot_anafi_ai_step_asset.py) · [USD 检查](asset_tools/tools/inspect_usd.py) |
| [history/](history/) | 原始步骤 0–14 和结果归档中留存的早期仿真快照 | [步骤 0：UR5 定点抓放原型](history/legacy/step_00_ur5_virtual_pick_place.py) |

算法与实验源码是分类目录中的普通文件，内容与原项目一致。各子目录内 `steps/` 是算法、阶段或候选，`tools/` 是运行、训练、分析与审计脚本，`protocols/` 是轻量的实验协议或参数。逐文件旧路径、兼容运行路径与 SHA-256 对照见 [code-index.tsv](code-index.tsv)。共享研究合同另见 [reinforcement_learning/contract/](reinforcement_learning/contract/)。

## 校验与运行

在 `simulation/` 目录执行：

```bash
python3 -B scripts/sync.py check
python3 -B scripts/sync.py materialize .runtime
python3 -B .runtime/tools/test_step_30_5_sac_backend.py
```

分类源码不直接替代原运行路径：历史脚本用相对路径加载 `steps/`、`tools/` 和 `results/`，因此先把源码还原到一个新建的兼容运行目录。校验和还原工具只需 Python 3.10 及以上；SAC 单元测试另需 NumPy、PyTorch，可用 CPU。测试会写临时运行目录的结果，不能覆盖已有文件。不要在原项目的冻结结果目录运行测试或重新开启封存评估。

完整场景需要匹配的 NVIDIA Isaac Sim 和资产；轻量插入环境不能代替完整 Isaac 仿真。准备与本地原项目 `仿真/assets/` 和 `仿真/assets_sources/` 对应的资产后，将它们放在兼容目录的同名位置；夹爪 URDF 的绝对网格路径可能需要重新生成。主要依赖包括 Parrot ANAFI Ai 派生资产、ROS-Industrial Robotiq 2F-85（源提交 `45196f6`）、Isaac Sim Kaya 示例的相机外观和 Isaac Sim 资源库的 Flexiv Rizon 4。历史实验训练还需其清单指定的示教数据、权重与场景版本，完整项目审计需原项目文档和实验结果。历史脚本可能带本机 Python 路径，需要在目标机器重新配置。源码版不包含第三方大资产、模型权重、示教数据、视频、结果全集、实机代码或手眼标定数据。

仿真编号和结论沿用原项目：步骤 31.6 按事前约定的条件未执行，31.7 只进行证据整理。步骤 30–31 不应表述为所有候选方法均通过验收。

## 同步维护

已有仿真运行工程仍是维护源。原工程新增或修正源码后，在本目录更新分类副本并核验：

```bash
python3 -B scripts/sync.py export /path/to/drone_battery_swap_sim
python3 -B scripts/sync.py check --project /path/to/drone_battery_swap_sim
git status --short -- .
```

同步不会自动执行 Git 提交或推送，也不会碰现有实验结果。需要完整运行任一阶段时，应按原项目的阶段索引准备对应输入；不要把生成的 `.runtime/` 提交到 Git。
