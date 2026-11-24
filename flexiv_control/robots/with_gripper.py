"""Compose an unchanged arm backend with an independently connected gripper."""
import math

from robot_interface import RobotInterface
from grippers.polling import keep_status_polling


class RobotWithGripper(RobotInterface):
    def __init__(self, arm, gripper):
        self.arm = arm
        self.gripper_driver = gripper
        self.last_gripper_result = None
        self._connected = False
        self._polling = None
        self._check_link = lambda: None

    def connect(self):
        if self._connected:
            return
        try:
            self.gripper_driver.connect()
            # Start before arm.connect(): enabling/connecting an arm can take
            # seconds, longer than the gripper's communication watchdog.
            self._polling = keep_status_polling(self.gripper_driver)
            self._check_link = self._polling.__enter__()
            self.arm.connect()
            self.check_gripper_connection()
            self._connected = True
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self):
        try:
            self.arm.disconnect()
        finally:
            self._connected = False
            try:
                if self._polling is not None:
                    self._polling.__exit__(None, None, None)
            finally:
                self._polling = None
                self._check_link = lambda: None
                self.gripper_driver.disconnect()

    def check_gripper_connection(self):
        self._check_link()

    def get_state(self):
        return self.arm.get_state()

    def get_joint_angles(self):
        return self.arm.get_joint_angles()

    def get_ee_pose(self):
        return self.arm.get_ee_pose()

    def move_joints(self, joints, **kwargs):
        self.check_gripper_connection()
        callback = kwargs.get("state_callback")
        if callback is not None:
            def checked_callback(state):
                self.check_gripper_connection()
                return callback(state)
            kwargs["state_callback"] = checked_callback
        result = self.arm.move_joints(joints, **kwargs)
        self.check_gripper_connection()
        return result

    def move_ee_pose(self, pose, **kwargs):
        self.check_gripper_connection()
        result = self.arm.move_ee_pose(pose, **kwargs)
        self.check_gripper_connection()
        return result

    def move_gripper_state(self, state, **kwargs):
        self.check_gripper_connection()
        self.last_gripper_result = self.gripper_driver.move_state(state, **kwargs)
        return self.last_gripper_result

    def get_gripper_state(self):
        return self.gripper_driver.get_state()

    def get_gripper_status(self):
        return self.gripper_driver.read_status()

    def require_gripper_ready(self):
        self.check_gripper_connection()
        return self.gripper_driver.require_ready()

    def activate_gripper(self):
        return self.gripper_driver.activate()

    def open_gripper(self, **kwargs):
        return self.move_gripper_state(1.0, **kwargs)

    def close_gripper(self, **kwargs):
        return self.move_gripper_state(0.0, **kwargs)

    def move_gripper(self, width, **kwargs):
        width = float(width)
        if not math.isfinite(width) or not 0 <= width <= self.gripper_driver.max_width_m:
            raise ValueError("Gripper width must be in [0, max_width_m].")
        return self.move_gripper_state(width / self.gripper_driver.max_width_m, **kwargs)

    def stop(self):
        try:
            self.arm.stop()
        finally:
            self.gripper_driver.stop()
