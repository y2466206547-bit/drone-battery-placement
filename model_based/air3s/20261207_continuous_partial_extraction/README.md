# Air 3S 旧电池连续部分退出源码快照

Flexiv Rizon 4-062206、Robotiq 2F-85 加打印指尖、Gemini 305。复制的是两轮实际运行脚本。
`first/` 用新旧尾灯的三维差量传递闭爪点。`height_corrected/` 保留水平方向求解，
高度改用同工位、现场确认两侧贴合的参考姿态。`common/` 保存当时由临时目录导入的共用辅助源码。

历史运行从 `LFD/` 使用 `.venv-teaching/bin/python`。计划程序的输入为静止 RGB-D、TCP、夹爪回读、手眼和实测工位朝向，需联机只读计算逆解。
执行程序读取该计划并直接发出实机命令。源码保留当时的临时目录和采集编号，归档用下表查阅同一输入。新的实机运行应采集当时的工位与目标位姿。

| 资料 | 位置 |
| --- | --- |
| 第一轮准备 | [RGB-D 与设备读数](../../../real_robot_data/commissioning/20261207T140122.678307Z) |
| 抬高复测准备 | [RGB-D 与设备读数](../../../real_robot_data/commissioning/20261207T141001.854754Z) |
| 现场确认两侧贴合的旧参考 | [闭爪位姿与参考画面](../../../real_robot_data/commissioning/20261207T135154.390167Z) |
| 两轮结果 | [结果摘要](../../../results/air3s_continuous_partial_extraction_20261207.md) |
| 配置和源文件校验值 | [清单](../../../results/air3s_continuous_partial_extraction_20261207_manifest.json) |

从项目根目录执行以下命令可离线读出两轮结果。

```bash
python3 -m json.tool real_robot_data/commissioning/20261207T140747.495511Z/result.json
python3 -m json.tool real_robot_data/commissioning/20261207T141125.405810Z/result.json
```
