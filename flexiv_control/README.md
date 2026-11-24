# Flexiv RDK 1.7 与夹爪控制

当前后端使用官方 `flexivrdk==1.7.0`，用于机器人软件 **3.9.x**（现场版本 3.9.3）。
从 VLMasAM 提取的代码已迁移；原 VLMasAM 项目未修改。

## 安装

官方 1.7 wheel 支持 Python 3.10 / 3.12；原 `manip-agent` 的 Python 3.11 不适用。
在 `flexiv_control` 目录执行：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

本工作区已安装 `.venv`，直接 `source .venv/bin/activate` 即可。
不再需要 pybind11 或本地 C++ 编译。`third_party/flexiv_rdk/` 和
`robots/flexiv/flexiv_pybind.cpp` / `flexivrdk08*.so` 是保留的 **0.8 历史文件**，
运行代码不会加载它们；`build_binding.sh` 会提示新安装方法并退出。
`EXTRACTION_MANIFEST.json` 仅记录迁移前的提取快照，不代表当前文件哈希或验证状态。

## 连接与只读检查

1. 在机器人连接页面查到完整序列号，例如 `Rizon4-123456`。
2. 机器人端启用 RDK 许可证及 Ethernet 远程服务。
3. 配置本机有线网络；`--local-ip` 是本机地址，不是机器人 IP。

```bash
export FLEXIV_ROBOT_SN='Rizon4-123456'  # 替换为实际序列号
python robots/flexiv/flexiv.py --local-ip 192.168.2.104
```

该入口只连接、读取软件版本/运行状态/关节/TCP，不清故障、不使能、不初始化夹爪。
也可直接传序列号：`python robots/flexiv/flexiv.py Rizon4-123456 --local-ip 192.168.2.104`。
RDK 1.7 根据序列号发现机器人，已移除旧 `robot_ip` 参数。

```python
from robot_interface import create_robot

with create_robot(
    "flexiv", robot_sn="Rizon4-123456", local_ip="192.168.2.104",
    enable_on_connect=False,
) as robot:
    print(robot.get_joint_angles())
    print(robot.get_ee_pose())
```

省略 `robot_sn` 时读取 `FLEXIV_ROBOT_SN`；省略 `local_ip` 时允许 SDK 使用所有网卡。
默认 `enable_on_connect=True` 会清除故障并使能机器人，运动需要急停解除和自动远程模式。

## 运动接口

使能连接后可以调用 `move_joints(q, speed_factor=0.05)`、
`move_ee_pose(pose, duration_s=5.0)`、`go_home()` 和 `freedrive()`。
自由拖动需要机器人上已安装 `PLAN-FreeDriveAuto` 计划。

关节角 rad，位置 m，位姿矩阵 4×4，四元数 wxyz。
**RDK 1.7 的 TCP 目标及反馈使用 world 坐标系**；使用原来的 base 坐标目标前必须核对
world/base 是否重合。笛卡尔控制显式关闭六轴力控制，使用 SDK 默认运动限速。
`duration_s` 仅影响超时，不指定轨迹时长；`confirm` 不会弹出交互确认。
超时会停止运动并输出最后位置、姿态、关节、速度和 world 外力信息。
1.7 状态已无 `tcp_pose_des`，不再输出该字段。

`test_flexiv.py` 是真实运动示例，会执行文件中的预设目标：

```bash
python test_flexiv.py --robot-sn Rizon4-123456 --local-ip 192.168.2.104
```

运行前核对目标及坐标系。离线测试不要运行此文件。

## 夹爪

原生 RDK：`gripper` 必须是 Flexiv Elements 中的实际夹爪配置名。
首次使用会调用 `Gripper.Enable(name)`，不再把名称当作无效标记。
开度范围来自 `params()`，反馈来自 `states()`；单位为 m、m/s、N。
如设备需要初始化，先按其说明在示教器完成初始化；本封装不自动执行 `Init()`。

独立 USB Modbus Robotiq 2F-85 保持原接口：

```python
with create_robot(
    "flexiv", robot_sn="Rizon4-123456", local_ip="192.168.2.104",
    enable_on_connect=False, gripper_backend="usb_modbus",
    gripper="robotiq-2f-85", gripper_serial_port="/dev/ttyUSB0",
) as robot:
    print(robot.get_gripper_state())
```

USB 连接不会自动激活，速度/力范围为 0–255。
独立夹爪工具不需要手臂连接：

```bash
python test_utils/check_usb_gripper.py --gripper-serial-port /dev/ttyUSB0
python test_robotiq2f-85.py --help
```

## 离线验证

```bash
python -m unittest discover -s test_utils -v
```

迁移依据：
- https://github.com/flexivrobotics/flexiv_rdk/tree/v1.7 （commit `72cc00a137d7dd18816ee5676cc94b630061709b`）
- https://www.flexiv.com/software/rdk/manual/v1.x/robot_software_compatibility.html
