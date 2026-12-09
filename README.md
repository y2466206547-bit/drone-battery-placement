# 无人机自动换电 / Drone Battery Swap

本项目用机械臂完成无人机电池的取出、回收和插入。仓库分为仿真研究、实机示教与控制，以及手眼标定。按你要看的内容进入对应目录：

| 你想看什么 | 从哪里开始 | 这里有什么 |
| --- | --- | --- |
| 完整换电仿真、视觉与学习算法 | [simulation/](simulation/README.md) | 步骤 0–31：运动控制、腕部视觉、仿真 LfD、SAC、QDR 和实验验证 |
| 实机示教怎么采集 | [LFD/](LFD/README.md) · [采集入口](LFD/teaching/README.md) | Flexiv 机械臂、Robotiq 夹爪和 Orbbec 相机的示教采集；与 `simulation/lfd/` 的仿真示教训练不同 |
| 实机传统方法怎么做 | [model_based/](model_based/README.md) | 木块抓取入槽与 DJI Air 3S 电池的几何定位、接触检查和拔出试验；不依赖学习策略 |
| 实机机械臂和夹爪怎么接入 | [flexiv_control/](flexiv_control/README.md) | Flexiv RDK、机械臂和夹爪接口，以及设备只读检查入口 |
| 手眼标定怎么采集和求解 | [hand-eye-calibration/](hand-eye-calibration/README.md) | 通用采集、求解程序和历史标定；历史机型的外参不能直接用于当前装配 |
| 找 Flexiv 当前项目采用的标定记录 | [new hand-eye-calibration/](new%20hand-eye-calibration/README.md) | 2026-11-27 的腕部标定，含 19 组图像和位姿、标定矩阵及对应硬件与 TCP 说明 |

第一次看仿真，建议先看 [完整换电主程序](simulation/control/pick_place_ik.py)，再按 [仿真代码导航](simulation/README.md) 找对应算法与验证脚本。仿真源码不包含 Isaac Sim 安装包、第三方资产、完整实验数据和训练权重；复现之前请先看仿真 README 的依赖与运行说明。仿真验证和实机验证是两套证据，不能互相替代。
