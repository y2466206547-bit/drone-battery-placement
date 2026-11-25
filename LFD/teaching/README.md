# Flexiv 实机拖拽示教

采集程序面向 Flexiv Rizon 4、USB–RS485 直连的 Robotiq 2F-85 和 Orbbec Gemini 305。机械臂的 Free Drive 在 Flexiv Elements 上操作。这个程序只用 RDK 读取关节和 TCP，夹爪动作来自终端按键。RGB-D 相机在程序运行期间持续出流，按 `r` 后才将新数据存入一条示教。

## 本课题采集范围（2026-11-25）

可以录下完整换电时间线，保留解锁、取旧、回收、取新与插入等事件。按当前研究计划，从真实上游到达的仓口外、未接触状态起，提取局部插入示教至坐底；不用固定时间或标记自动判断解锁、锁止或允许策略接管。补做局部示教时也要覆盖上游实际到达的安全偏差，不把样件重摆成理想状态。

采集器当前提供原始观测、操作事件和示教位姿，不直接产生训练动作标签或正式实验数据。按统一时钟和仓口/工具坐标构造相对动作或局部修正，区分操作者命令、实际回读和可能含人工引导的力估计；接触力数据先校验。整体按episode划分数据，局部片段不跨集合。协议和安全授权以 [实机实验协议](../../real_robot/experiment_protocol_draft.md) 为准；合成样例和单设备试录不计入实机任务示教。

## 源码和环境

| 本地目录 | 上游版本与用途 |
| --- | --- |
| `third_party/universal_manipulation_interface` | `d095ba9`，包含 UMI 的 Diffusion Policy 训练与数据加载代码。 [UMI](https://github.com/real-stanford/universal_manipulation_interface) |
| `third_party/flexiv_rdk` | `v1.7` / `72cc00a`，对应本机 `flexivrdk` 1.7.0，供查阅 Python 示例和状态接口。 [Flexiv RDK](https://github.com/flexivrobotics/flexiv_rdk/tree/v1.7) |
| `third_party/pyorbbecsdk` | `v2-main` / `68cdfa1`，供查阅 RGB-D 采集和标定接口。运行时使用本地 `pyorbbecsdk2==2.1.3`。 [Orbbec SDK](https://github.com/orbbec/pyorbbecsdk/tree/v2-main) |

首次从 GitHub 获取本项目后，在 `LFD` 运行以下命令获取上游源码。

```bash
mkdir -p third_party
git clone https://github.com/real-stanford/universal_manipulation_interface.git third_party/universal_manipulation_interface
git -C third_party/universal_manipulation_interface checkout --detach d095ba9
git clone --depth 1 --branch v1.7 https://github.com/flexivrobotics/flexiv_rdk.git third_party/flexiv_rdk
git clone --branch v2-main https://github.com/orbbec/pyorbbecsdk.git third_party/pyorbbecsdk
git -C third_party/pyorbbecsdk checkout --detach 68cdfa1
```

`teaching/probe_robotiq_2f_status.py` 复用了项目已有的 Linux Modbus RTU 探针。现有 `.venv-teaching` 继承本机 Python 3.12 环境的 NumPy、OpenCV 和 Flexiv RDK，并在 `LFD` 内安装 Orbbec Python SDK。如果需要重建这个采集环境，从带有 NumPy、OpenCV 和 RDK 1.7.0 的 Python 运行以下命令。

```bash
python3 -m venv --system-site-packages .venv-teaching
.venv-teaching/bin/python -m pip install --no-deps pyorbbecsdk2==2.1.3
```

## 使用

从 `LFD` 目录运行。先独立确认 RGB-D 图片和深度是否完整。检查命令会保存一对预览图和 30 对帧的时间戳到 `data/camera_checks/`。

```bash
.venv-teaching/bin/python -m teaching.record --check-camera
```

如果 Orbbec SDK 提示 `openUsbDevice failed`，先检查当前 Linux 用户对相机 USB 节点是否有读写权限，并检查是否有其他程序占用相机。本机检查时相机节点归 `root:root`，SSH 用户缺少写权限。可以在远程终端使用 `lsusb -d 2bc5:0840` 核对当前 Bus 与 Device 编号，再临时给登录用户开放该节点。重新插拔后设备编号和临时权限可能变化。

```bash
lsusb -d 2bc5:0840
# 下例对应 Bus 001、Device 029，按上一条命令的实际结果替换。
sudo setfacl -m "u:$(id -un):rw" /dev/bus/usb/001/029
.venv-teaching/bin/python -m teaching.record --check-camera
```

长期配置可参考 `third_party/pyorbbecsdk/scripts/env_setup/install_udev_rules.sh`。 [Orbbec Linux 安装说明](https://github.com/orbbec/pyorbbecsdk/tree/v2-main#linux)

在 VS Code 的 SSH 终端启动采集。`<实际序列号>` 用 Elements 或铭牌上看到的飞西序列号替换。`192.168.2.102` 是此前检测到的电脑侧有线网口地址，换网口地址后同步修改。默认夹爪串口是 `/dev/ttyUSB0`，站号 `9`。

```bash
.venv-teaching/bin/python -m teaching.record \
  --robot-sn '<实际序列号>' --local-ip 192.168.2.102 \
  --gripper-port /dev/ttyUSB0
```

在 Elements 中按现场流程开启 Free Drive。先确认示教时相机能看到仓口和指尖，再按以下键，均无需回车。 [Flexiv Free Drive 操作指南](https://www.flexiv.com/software/rdk/manual/free_drive.html)

| 键 | 操作 |
| --- | --- |
| `r` / `s` | 开始录制 / 保存已完成示教，可重复录多条 |
| `f` | 保存为操作者标记的失败示教 |
| `o` / `c` | 向夹爪发送张开 / 闭合目标，后台继续采集关节和图像 |
| `a` | 空闲时请求夹爪激活，激活过程可能移动夹指 |
| `1`–`6` | 标记解锁、拔出、放旧电池、夹新电池、新电池对准、插入并锁止 |
| `q` / `Ctrl+C` | 退出，有未保存的示教时保留为 `interrupted` |

夹爪位置采用控制器原始刻度 `0–255`。默认开到 `0`、关到 `255`，速度和力度采用 Robotiq 寄存器最低值。上电后可先空载核对行程，使用 `--open-position`、`--close-position`、`--gripper-speed`、`--gripper-force` 调整到现场确认的值。夹爪串口由采集程序独占。机械臂报告故障、急停、遥测超时或写盘失败时，采集程序会将当前条目标为中断。现场急停用设备硬件按钮。

## 每条示教的数据

文件写到 `data/demonstrations/<UTC 时间>/`。`--mock` 使用相同按键和文件结构，输出单独放在 `data/simulated/`。

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 开始与结束时间、设备配置、相机内外参、采样计数和完成状态 |
| `robot.jsonl` | 关节角和角速度、世界系 TCP `[x,y,z,qw,qx,qy,qz]`、TCP 力/力矩估计和状态，默认请求 50 Hz |
| `gripper.jsonl` | 夹爪回读和目标原始位置、电流、状态和故障，默认请求 20 Hz |
| `camera.jsonl` | 相机帧索引、设备与主机时间、图像文件名及每单位对应的深度毫米数。相机优先选可用的 30 FPS 配置 |
| `rgb/*.jpg` / `depth/*.png` | RGB 图像和未做 D2C 对齐的原始 16 位深度图 |
| `events.jsonl` | 示教边界、阶段标记、夹爪指令以及对应的串口回执。回执表示设备收到命令，夹爪实际到达状态从连续回读判断 |

`t_ns` 使用同一台主机的单调时钟。机械臂和夹爪保留查询起止时间，相机保留两路设备时间戳和主机收帧时间。相机–TCP 手眼外参、三个设备之间的延迟补偿、UMI Zarr 导出和训练动作构造在后续环节处理。
