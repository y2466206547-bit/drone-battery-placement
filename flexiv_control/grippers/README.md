# USB Robotiq 控制

主目录 README 包含 Flexiv 与独立 USB 夹爪的使用方式。全部 USB 参数定义见 config.py。
连接不会自动激活；激活需要显式调用。归一化开度 0 为闭合，1 为打开。速度与力使用 0–255 整数。
串口应使用实际设备路径，开闭端点需按设备标定。polling.py 和 robots/with_gripper.py 提供连接期间的状态轮询及错误传播。
