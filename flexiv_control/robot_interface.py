from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

import numpy as np


class RobotInterface(ABC):
    """Common interface for robot backends used by this project.

    Implementations should use SI units:
      - joint angles in radians
      - positions in meters
      - poses as 4x4 homogeneous transforms
    """

    @abstractmethod
    def connect(self) -> None:
        """Open any long-lived connection required by the backend."""

    def disconnect(self) -> None:
        """Close any long-lived connection required by the backend."""

    def __enter__(self) -> "RobotInterface":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.disconnect()

    @abstractmethod
    def get_state(self) -> Mapping[str, Any]:
        """Return one robot state sample."""

    @abstractmethod
    def get_joint_angles(self) -> np.ndarray:
        """Return current joint angles as a 1D array."""

    @abstractmethod
    def get_ee_pose(self) -> np.ndarray:
        """Return current end-effector pose as a 4x4 transform."""

    @abstractmethod
    def move_joints(self, joints: Sequence[float], **kwargs: Any) -> None:
        """Move to absolute joint angles."""

    def move_ee_pose(self, pose: np.ndarray, **kwargs: Any) -> None:
        """Move to an absolute end-effector pose.

        Backends that do not provide Cartesian control or IK should leave this
        method unimplemented instead of approximating silently.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement move_ee_pose()")

    def open_gripper(self, **kwargs: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not implement open_gripper()")

    def close_gripper(self, **kwargs: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not implement close_gripper()")

    def move_gripper(self, width: float, **kwargs: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not implement move_gripper()")

    def move_gripper_state(self, state: float, **kwargs: Any) -> None:
        """Move gripper by normalized state: 0.0 closed, 1.0 open.

        Each backend maps this normalized command to its own control space.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement move_gripper_state()")

    def get_gripper_state(self) -> float | None:
        """Return normalized gripper state, or ``None`` when feedback is unavailable."""
        return None

    def require_gripper_ready(self) -> None:
        """Optional preflight for external grippers; must not activate or move."""

    def stop(self) -> None:
        """Best-effort stop/hold command for backends that support it."""


def create_robot(robot_type: str, *, gripper_backend: str = "native", **kwargs: Any) -> RobotInterface:
    """Create a robot backend by name.

    Example:
        robot = create_robot("flexiv", robot_sn="Rizon4-123456")
    """
    key = robot_type.strip().lower()
    from grippers.config import USB_OPTIONS

    if gripper_backend not in {"native", "usb_modbus"}:
        raise ValueError(f"Unknown gripper backend: {gripper_backend!r}")
    if gripper_backend == "usb_modbus":
        from grippers.robotiq_modbus import RobotiqModbusGripper
        from robots.with_gripper import RobotWithGripper

        model = str(kwargs.pop("gripper", "robotiq-2f-85")).lower().replace("_", "-")
        if model not in {"robotiq-2f-85", "robotiq", "robotiq-2f85", "2f85", "2f-85"}:
            raise ValueError("usb_modbus currently supports Robotiq 2F-85 only.")
        if kwargs.get("gripper_command") is not None:
            raise ValueError("Cannot combine USB gripper with a native custom gripper command.")
        options = {dest: kwargs.pop(name, default) for name, (dest, _, default) in USB_OPTIONS.items()}
        gripper = RobotiqModbusGripper(**options)
        kwargs["gripper"] = None
        arm = create_robot(robot_type, **kwargs)
        return RobotWithGripper(arm, gripper)
    # Keep USB settings in a config when switching back to the native backend.
    for name in USB_OPTIONS:
        kwargs.pop(name, None)
    if key in {"flexiv", "rizon"}:
        from robots.flexiv.flexiv import FlexivRobot

        return FlexivRobot(**kwargs)
    raise ValueError(f"Unsupported robot type: {robot_type!r}")
