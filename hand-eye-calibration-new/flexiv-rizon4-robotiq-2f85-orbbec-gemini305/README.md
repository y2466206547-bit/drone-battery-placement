# Flexiv Rizon 4 + Robotiq 2F-85 + Orbbec Gemini 305 手眼标定

这套标定在 2026 年 11 月 27 日采集，相机安装在机械臂腕部。

| 硬件 | 型号 |
| --- | --- |
| 机械臂 | Flexiv Rizon 4 |
| 夹爪 | Robotiq 2F-85 |
| 腕部相机 | Orbbec Gemini 305 |
| 标定板 | 6 × 6 AprilTag 36h11 网格，标签黑框边长 55 mm，净间距 16.5 mm |

- [手眼标定矩阵](../captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json)中的 `T_camera_to_gripper` 将相机坐标变换到标定时配置的 TCP，平移单位为米。该 TCP 相对法兰沿 Z 轴偏移 150 mm。
- [采样数据](../captures/flexiv-checker-grid-20261127T082744Z/)包含 19 组图像与机械臂位姿，其中 15 组用于求解，4 组用于留出验证。
- [采集元数据](../captures/flexiv-checker-grid-20261127T082744Z/capture_metadata.json)记录相机内参和机器人位姿参考系。
