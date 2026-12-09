# New hand-eye calibration

这是 2026-11-27 在 Flexiv Rizon 4、Robotiq 2F-85 和 Orbbec Gemini 305 上采集的腕部手眼标定，迁移自提交 `fe3b107`。结果只对应当时的相机安装和 TCP（沿法兰 Z 轴偏移 150 mm），不能直接当作其他装配的外参。

- [硬件、靶板和坐标系说明](flexiv-rizon4-robotiq-2f85-orbbec-gemini305/README.md)
- [标定矩阵和留出验证](captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json)
- [原始采样](captures/flexiv-checker-grid-20261127T082744Z/)：19 组图像、位姿及采集元数据，15 组求解、4 组留出验证。
- [通用采集和求解工具](../hand-eye-calibration/README.md)：原有程序和历史 Franka / UR3 记录仍在 `hand-eye-calibration/`；此处不重复存放脚本。
