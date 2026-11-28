# 手眼标定

从 VLMasAM 的 `hand-eye-caliberation/` 提取，原始标定结果和数据保持字节不变。
现场采集使用相邻 `../flexiv_control/` 的 Flexiv RDK 1.7 后端；离线求解可读取历史 Franka / UR3 数据。

## Flexiv Rizon 4 + Robotiq 2F-85 + Orbbec Gemini 305

[查看这套硬件的标定矩阵、原始采样和 TCP 参考](flexiv-rizon4-robotiq-2f85-orbbec-gemini305/)。

## 文件

- `capture.py`：ChArUco / AprilTag 网格检测、图像与位姿采样。
- `calibrate.py`：TSAI / PARK / HORAUD / ANDREFF / DANIILIDIS 求解及运动一致性残差。
- `save_state.py`、`utils.py`：只读 Flexiv TCP/关节状态，不清故障、不使能、不操作夹爪。
- `camera_interface.py`：RealSense、Orbbec 等相机后端。
- `calibration_io.py`：新旧标定结果的明确方向读取。
- `hand-eye-info/`：4 个历史手眼 JSON 结果和标定板参数。
- `captures/`：历史图像与位姿备份，以及 2026 年 11 月 27 日的 Flexiv 腕部标定采样。
- `temp/`：约 97 MB 历史采集资料，含腕部手眼、固定相机普通/严格筛选结果 3 个 YAML。
- `robot_state.json`：历史状态快照，不代表当前机器人状态。
- `third_party/pyorbbecsdk/`：从原项目复制的 Linux x86_64 CPython 3.10 Orbbec 运行库、配置及扩展。
- `verification/`：离线复算结果及日志，与原始结果分开保存。
- `RESULTS_INDEX.json`：结果来源、矩阵字段及数据集清单。
- `EXTRACTION_MANIFEST.json`：源文件与提取文件的 SHA256 清单。

## 环境

推荐独立 Python 3.10 环境，与 RDK 1.7 和随附 Orbbec 运行库匹配：

```bash
cd /home/yjk/Documents/Projects/drone-battery-placement/hand-eye-calibration
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-flexiv.txt
```

仅离线求解可只安装 `requirements.txt`。RealSense 采集额外安装 `requirements-realsense.txt`。
OpenCV 使用带 aruco 的 contrib 4.11，避免与旧版系统 OpenCV 混用。
Orbbec SDK 必须匹配 Python ABI 和操作系统；其他环境需要安装匹配的 SDK。
采集窗口需要桌面显示环境。

## 采集新 Flexiv 数据

机器人端开启 RDK Ethernet 服务，将相机固定到 TCP 对应末端，标定板在采集期间保持固定。
本脚本只读取状态；手动或通过示教器改变末端姿态，停稳后采样，覆盖不同旋转轴。
当前 TCP 配置和相机安装位置改变后需重新标定。

```bash
export FLEXIV_ROBOT_SN='Rizon4-实际序列号'
python save_state.py --local-ip 192.168.2.104 --output new_robot_state.json
python capture.py --camera orbbec-gemini305 \
  --local-ip 192.168.2.104 --board-key charuco_5x5_40mm \
  --save-dir captures/flexiv-orbbec-session1
```

可用 `--robot-sn` 替代环境变量。`--local-ip` 是电脑网卡地址。
窗口内 `s` 保存有效检测，`q` 或 Esc 退出；不自动移动机械臂。
RealSense 使用 `--camera realsense-d435i`。AprilTag 板使用 `--board-key apriltag_36h11_7x5_30mm`。
板的尺寸、字典和 ID 必须与实物一致。
图像和机器人位姿为顺序读取，需停稳后保存，不保证硬件时间同步。

每个数据集保存 `capture_metadata.json`，记录相机内参与机器人序列号。
新采样为 schema 2，位姿参考系明确为 RDK world。禁止向历史数据目录追加或混合不同相机参数/机械臂。

## 求解

```bash
python calibrate.py --robot-type flexiv --camera orbbec-gemini305 \
  --save-dir captures/flexiv-orbbec-session1 \
  --output hand-eye-info/flexiv-orbbec-session1.json
```

已有输出文件会被拒绝覆盖，重新计算时请换输出名。
默认眼在手上；固定相机且标定板固定在末端时用 `--no-eye-in-hand`。
至少需要 3 组姿态，实际应采集更多有充分旋转变化的数据。残差仅反映一致性，不等于绝对定位精度。
历史 `temp/calib_result/parameter/sample_*.json` 使用另一套采样格式；本次原样归档，不能直接传给此 `calibrate.py`。

## 矩阵方向

新文件统一使用 `T_source_to_target` 表示把 source 坐标变换到 target：

- 采样 `T_gripper_to_reference`：TCP/末端 → world；`T_board_to_camera`：标定板 → 相机。
- 眼在手上结果 `T_camera_to_gripper`：相机 → TCP/末端。
- 固定相机结果 `T_camera_to_reference`：相机 → world（或历史数据的 base）。

旧 JSON 的 `T_gripper_to_camera` 名称反了，实际保存相机 → 末端；旧样本 `T_base_to_gripper` 为末端在基座中的位姿，`T_camera_to_board` 为板在相机中的位姿。求解器兼容这些旧字段，不改写原文件。
不要按字段字面含义再次错误求逆。使用：

```python
from calibration_io import load_camera_to_gripper, load_camera_to_reference
T_camera_to_tcp = load_camera_to_gripper("hand-eye-info/ur3-realsensed435i.json")
T_camera_to_base = load_camera_to_reference("temp/calib_result/parameter/exterior_to_base_aprilgrid.yaml")
```

RDK 1.7 的 TCP 位姿在 world 坐标系中；不能默认为旧版 base。固定相机输出会记录参考系。

## 离线验证

```bash
python -m unittest discover -s tests -v
```

包含矩阵方向兼容、无效旋转拒绝、新采样格式、参考系混用拒绝、只读连接参数，以及已知外参的合成手眼求解。
4 组 captures 数据已复算到 verification/；其中 5 畸变系数备份残差较大，仅保留作历史资料。
上述离线测试与历史数据复算用于验证求解和读取逻辑。不同安装与 TCP 下的实际标定精度需在现场验证。
