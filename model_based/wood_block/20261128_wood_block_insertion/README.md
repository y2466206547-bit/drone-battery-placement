# 2026-11-28 木块入槽联调代码快照

保存 Flexiv Rizon 4、Robotiq 2F-85 和 Orbbec Gemini 305 在桌面木块工位联调时使用的源码。两次复测使用同一份 `source/scripts/flexiv_wood_slot_record_n28.py`。第一次闭爪移位后松爪撤回，第二次以重测后的取料位置完成入槽。第二次从取料悬停位恢复，入口参数、两次计划和输入均登记在 [清单](manifest.json) 中。

此 GitHub 版不包含原始 PNG，现场脚本里的设备编号和内网地址也已换成占位值。下文的哈希清单和离线复核命令针对本地原始归档；不能在 GitHub 版直接通过原清单的完整校验。

- `source/scripts/` 保留现场入口、标定板与槽口定位、夹爪和机械臂控制、录像以及两次方案准备脚本。
- `source/LFD/`、`source/tools/` 和 `source/drone-battery-placement/` 保存当时调用的项目内模块、标定板配置和外参 JSON。各副本与本机留存原件的字节一致，清单记录原件路径、修改时间及 SHA-256。
- `inputs/` 保存两次试验的计划、起始图像和内参，以及第二次的槽口参考和最终对位回放帧。原始取料模板 JSON 保留现场的绝对路径。
- [复测结果](../evidence/20261128_wood_block_insertion/summary.json) 保存原始测量结论、失败记录和下降监测索引。现场日志的成功结果对应本木块工位。

## 离线复核

从 `drone_battery_swap_sim` 根目录执行。此脚本只读文件和回放图像。

```bash
LFD/.venv-teaching/bin/python -B model_based/wood_block/20261128_wood_block_insertion/verify_offline.py .
```

复核逐文件校验哈希、读取两次起始计划并重放最终三帧对位。复核以最后一帧闭爪前日志里的 TCP 近似现场程序在闭爪时读到的位姿；回放用于核对方法和间隙检查，实时数值以当时的日志为准。软件包版本为归档时从原现场虚拟环境读出的版本。
