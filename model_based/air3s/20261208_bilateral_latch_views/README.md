# 平移工位的左右锁扣取景

2026-12-08 在新工位按最新 RGB-D 估计电池尾部。左侧取景用同一几何特征配准到曾拍清的相对观察位，
右侧搜索不同的横向斜拍角与取景偏移。两侧均从机尾高位走经点云和关节检查的轨迹。
右侧移动触发保护，利用停点拍摄。每侧保存三组 1280×800 原生 RGB-D 与静止 TCP。
脚本的工作目录为 `LFD/`。历史源码使用当时的临时路径，新轮需重新采集。

- [左侧原图](../../../real_robot_data/commissioning/20261208T034339.066441Z/left/hd/rgb/002.png)
- [右侧停点原图](../../../real_robot_data/commissioning/20261208T034339.066441Z/right/halt_hd/rgb/002.png)
- [测量记录](../../../real_robot_data/commissioning/20261208T034339.066441Z/photo_review.json)
- [触发保护的日志](../../../real_robot_data/commissioning/20261208T034339.066441Z/motion_events.jsonl)
- [当时生效的配置](../20261207_continuous_partial_extraction/visual_pregrasp_limits_at_5nm.json)

停车后按用户要求把共用外力矩变化上限改为 10 N·m。相应的单轴绝对力矩上限仍为 5 N·m。
调整为配置变更，双侧锁扣照片和现场回读截至当前停点。
