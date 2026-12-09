# 传统 Model-Based 实机方法

与 `LFD/` 并列，集中存放基于几何定位、逆运动学、传统控制和监测的实机试验。

## 从这里开始

| 目录 | 内容 | 先看哪里 |
| --- | --- | --- |
| [wood_block/](wood_block/) | 桌面木块抓取、对位和入槽试验；同时保留闭爪滑移后的撤回和重新对准记录 | [入槽代码快照](wood_block/20261128_wood_block_insertion/README.md) · [复测摘要](wood_block/evidence/20261128_wood_block_insertion/summary.json) |
| [air3s/](air3s/) | DJI Air 3S 旧电池的工位视觉对准、卡扣确认、分段拔出、承托换抓和取出后的放置；不是完整实机换电 | [离线几何准备入口](air3s/prepare_old_battery.py) · [双侧接触试验记录](air3s/20261208_bilateral_contact_extraction/README.md) |

GitHub 版保留源码、JSON 配置和实验说明，不含原始工位图像、录像、完整实机日志或示教数据。下文指向 `PROJECT_STATUS.md`、`results/`、`real_robot_data/`、`real_robot/` 的历史引用是原工程的本地路径。归档的机器人编号和内网地址在 GitHub 版使用占位值；本地原件没有改动。不要直接执行现场运动脚本：其中的姿态、工装尺寸和安全阈值只适用于记录的试验设置，不适用其他设备或工位。手眼标定的来源见 [Flexiv 标定归档](../new%20hand-eye-calibration/README.md)。

## 木块抓取与入槽

- [现场代码快照](wood_block/20261128_wood_block_insertion/README.md)保存两次复测的原始程序、依赖和输入。
- [复测结果](wood_block/evidence/20261128_wood_block_insertion/summary.json)记录闭爪移位后撤回、重新对准后完成入槽，以及间隙、横向漂移和力数据。
- [项目状态](../PROJECT_STATUS.md#实机步骤-4传统-model-based-木块抓取与入槽)保存过程、验收边界和后续工作。

## Air 3S 旧电池抓取准备

机身重新摆放或固定件调整后，先拍静止的 RGB-D 和配对末端状态。用当前工位的机身对称点或可见导轨建立纵向和中心线。在空载、开爪、仓口之外先校正左右侧倾、进给俯仰、水平偏航和横向中心。先在准备位复测四项，再执行朝仓口的接近。已经量到导轨方向时，接近轴按实测导轨定向。

水平工位当前采用各 **0.5°** 的侧倾和俯仰容差，机身纵向的水平偏航容差为 **1°**，导轨参考截面处的横向中心容差为 **1 mm**。四项用于接近前几何核对，闭合后仍要核验实际双侧卡扣。

从工程根目录执行[准备核对入口](air3s/prepare_old_battery.py)。以下示例复用已保存的静止采集和对应测量，不连接设备。

```bash
PYTHONPATH=LFD LFD/.venv-teaching/bin/python -B model_based/air3s/prepare_old_battery.py \
  real_robot_data/commissioning/20261207T132621.745626Z \
  real_robot_data/commissioning/20261207T132621.745626Z/lateral_center_summary.json
```

生成的 `old_battery_preflight.json` 记录与当前采集绑定的世界系基准和四项结果。传统接近入口从对应采集目录读取它，并结合动作前的现场图像复核。 [本轮核对结果](../real_robot_data/commissioning/20261207T132621.745626Z/old_battery_preflight.json) · [姿态与力保护配置](air3s/visual_pregrasp_limits.json)

后续传统 Model-Based 抓取每轮用当前 RGB-D 与 TCP 重建工位。尾面和机身特征用于粗定位，闭爪目标由当前双侧卡扣世界坐标、导轨方向与已标定的指尖接触点求解。接触点按拟使用的闭合开度标定。历史成功位仅用于对比。双侧被遮挡时，补取侧视或用经过实测复核的电池几何模型进行当前位姿配准，再检查两边的拟合残差、余量与退出路径。

准备入口读取现有格式的工位测量，可附带 `--contacts` JSON 离线求闭爪目标。文件需含准备采集的 `capture_id` 和 `middle_rgb_sha256`，以及 `latch_world_m`、`tip_tcp_m` 中成对的 `left`、`right` 三维中心。还需 `contact_position_raw`、`tip_calibration_id` 和依据实际接触面余量确定的 `max_contact_residual_mm`。仅有机身数据时输出 `coarse_guide_only`；接触数据齐全时输出闭爪 TCP 和两侧残差。这个入口离线验证了几何解算，双侧自动观测和实机执行衔接还需验证。 [准备入口](air3s/prepare_old_battery.py)

## Air 3S 连续初拔与承托松爪

固定工位分两轮验证开爪接近、闭爪、连续后拉和导轨承托松爪。接近和后拉各发一次轨迹。第二轮恢复此前确认过的闭爪高度，属于同工位对照。 [现场源码及输入](air3s/20261207_continuous_partial_extraction/README.md) · [实测结果](../results/air3s_continuous_partial_extraction_20261207.md)

## Air 3S 卡扣与短程初拔

[卡扣几何参考](../results/air3s_latch_alignment_reference_20261204.json)记录现场确认贴合时的尾面相对 TCP 位置、指尖闭合前移和轴向修正。[初拔、松爪和回位](../real_robot_data/commissioning/20261204T055227.979823Z/pull_release_summary.json)保存同步图像与结果。此轮机身未刚性固定，固定工位下的自动对中和重复性待验证。

从工程根目录运行离线回放。输入是归档的三帧静止 RGB-D、手眼外参与夹爪记录，输出为 JSON。

```bash
LFD/.venv-teaching/bin/python -B model_based/air3s/review_latch_alignment.py .
```

后续电池工位的传统方法按任务在本目录组织。实机协议和安全检查见[实机准备包](../real_robot/README.md)。示教采集、训练和策略部署见 [LFD](../LFD/README.md)。

电池工位每轮传统方法试验的过程、配置、结果和回退版本，按[电池实机记录与同步规则](../PROJECT_STATUS.md#电池实机记录与同步规则)登记。

从工程根目录离线回放木块快照。

```bash
LFD/.venv-teaching/bin/python -B model_based/wood_block/20261128_wood_block_insertion/verify_offline.py .
```
