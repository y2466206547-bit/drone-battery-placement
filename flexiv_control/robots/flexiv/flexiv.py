"""Flexiv RDK 1.7 backend for robot software 3.9.x.

Uses the official flexivrdk Python package (Python 3.10 or 3.12).
Connection requires a robot serial number and enabled Ethernet RDK service.
TCP poses and external wrenches use the RDK world frame, SI units, wxyz quaternions.
"""

from __future__ import annotations

import os
from importlib.metadata import version
from contextlib import contextmanager
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PROJECT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from robot_interface import RobotInterface  # noqa: E402

try:
    import flexivrdk
except ImportError as exc:
    raise ImportError("Install requirements.txt using Python 3.10 or 3.12; RDK 0.8 is no longer supported") from exc
if version("flexivrdk") != "1.7.0":
    raise RuntimeError("Robot software 3.9.x requires this project's pinned flexivrdk==1.7.0")

DEFAULT_NUM_JOINTS = 7
JOINT_TOLERANCE_RAD = 0.01
POS_TOLERANCE_M = 0.005
QUAT_TOLERANCE_DOT = 0.999  # ~2.6 deg


def _quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n == 0.0:
        return np.eye(3)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def _rot_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Return (qw, qx, qy, qz) from a 3x3 rotation matrix."""
    t = np.trace(R)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if i == 1:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


def _tcp_pose_to_matrix(tcp_pose: Sequence[float]) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] -> 4x4 homogeneous transform."""
    T = np.eye(4)
    T[:3, 3] = tcp_pose[:3]
    T[:3, :3] = _quat_to_rot(*tcp_pose[3:7])
    return T


def _matrix_to_tcp_pose(T: np.ndarray) -> list[float]:
    """4x4 homogeneous transform -> position and unit quaternion (w, x, y, z)."""
    quaternion = np.asarray(_rot_to_quat(np.asarray(T)[:3, :3]), dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Target pose produced an invalid quaternion")
    quaternion /= norm
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), *quaternion.tolist()]


class FlexivRobot(RobotInterface):
    """Flexiv Rizon backend using Flexiv RDK v1.7 (NRT modes only)."""

    def __init__(
        self,
        robot_sn: str | None = None,
        local_ip: str | None = None,
        num_joints: int = DEFAULT_NUM_JOINTS,
        joint_max_vel: float = 0.5,
        joint_max_acc: float = 1.0,
        gripper: str | None = None,
        gripper_velocity: float = 0.05,
        gripper_force_limit: float = 0.0,
        move_timeout_s: float = 60.0,
        enable_on_connect: bool = True,
    ):
        """
        Args:
            robot_sn: Robot serial number, or FLEXIV_ROBOT_SN environment variable.
            local_ip: Optional local IPv4 interface whitelist; None uses all interfaces.
            joint_max_vel / joint_max_acc: per-joint velocity/acceleration limits
                for NRT joint moves at speed_factor=1.0 [rad/s, rad/s^2].
            gripper: exact gripper configuration name in Flexiv Elements; None disables
                gripper support.
            gripper_velocity: finger opening/closing speed [m/s].
            gripper_force_limit: max force during position moves [N]; 0 = gripper default.
        """
        self.robot_sn = (robot_sn or os.environ.get("FLEXIV_ROBOT_SN", "")).replace(" ", "")
        if not self.robot_sn or "-" not in self.robot_sn:
            raise ValueError("Set robot_sn or FLEXIV_ROBOT_SN to the robot serial number (e.g. Rizon4-123456), not its IP")
        self.local_ip = local_ip
        self.num_joints = int(num_joints)
        self.joint_max_vel = float(joint_max_vel)
        self.joint_max_acc = float(joint_max_acc)
        self.gripper = gripper
        self.gripper_velocity = float(gripper_velocity)
        self.gripper_force_limit = float(gripper_force_limit)
        self.move_timeout_s = float(move_timeout_s)
        self.enable_on_connect = bool(enable_on_connect)

        self._robot: Any = None
        self._gripper: Any = None
        self._mode_set = False

    # ------------------------------------------------------------------ utils
    def _require_robot(self) -> Any:
        if self._robot is None:
            raise RuntimeError("FlexivRobot is not connected; call connect() first")
        return self._robot

    def _set_mode(self, mode: Any) -> None:
        self._require_robot().SwitchMode(mode)
        self._mode_set = True

    def _read_states(self) -> Any:
        return self._require_robot().states()

    def _wait_until_idle(self, timeout_s: float) -> None:
        robot = self._require_robot()
        start = time.monotonic()
        time.sleep(0.5)  # give the server a moment to register the command
        while robot.busy():
            if robot.fault():
                raise RuntimeError("Fault occurred on robot server during motion")
            if time.monotonic() - start > timeout_s:
                robot.Stop()
                raise TimeoutError(f"Flexiv motion did not finish within {timeout_s:.1f}s")
            time.sleep(0.2)

    # ------------------------------------------------------------- connection
    def connect(self) -> None:
        if self._robot is not None:
            return
        self._robot = flexivrdk.Robot(self.robot_sn, [self.local_ip] if self.local_ip else [])

        if not self.enable_on_connect:
            return

        if self._robot.fault():
            print("[flexiv] fault on robot server, trying to clear ...")
            if not self._robot.ClearFault():
                raise RuntimeError("Flexiv robot fault cannot be cleared")
            print("[flexiv] fault cleared")

        self._robot.Enable()
        start = time.monotonic()
        while not self._robot.operational():
            if time.monotonic() - start > 20.0:
                raise TimeoutError(
                    "Flexiv robot not operational: check E-stop released and "
                    "robot is in Auto (remote) mode"
                )
            time.sleep(1.0)
        print("[flexiv] robot connected and operational")

    @contextmanager
    def freedrive(self):
        """Run the installed hand-guiding plan; always stop on exit."""
        robot = self._require_robot()
        if "PLAN-FreeDriveAuto" not in robot.plan_list():
            raise RuntimeError("PLAN-FreeDriveAuto is not installed on this robot")
        if robot.fault() or robot.busy():
            raise RuntimeError("Cannot start free drive: robot is faulted or busy")
        attempted = False
        try:
            robot.Enable()
            deadline = time.monotonic() + 20.0
            while not robot.operational():
                if robot.fault() or time.monotonic() >= deadline:
                    raise RuntimeError("Flexiv did not become operational for free drive")
                time.sleep(.1)
            attempted = True
            self._set_mode(flexivrdk.Mode.NRT_PLAN_EXECUTION)
            robot.ExecutePlan("PLAN-FreeDriveAuto")
            time.sleep(.2)
            if robot.fault() or not robot.busy():
                raise RuntimeError("Free-drive plan did not remain running")
            yield self
        finally:
            if attempted:
                self.stop()

    def disconnect(self) -> None:
        self._gripper = None
        self._robot = None
        self._mode_set = False

    # ----------------------------------------------------------------- states
    def get_state(self) -> Mapping[str, Any]:
        states = self._read_states()
        q = np.asarray(states.q, dtype=float)
        T = _tcp_pose_to_matrix(states.tcp_pose)
        return {
            "q": q,
            "O_T_EE": T.T.flatten(),  # column-major, Franka convention
            "tcp_pose": list(states.tcp_pose),
            "timestamp": time.time(),
        }

    def get_joint_angles(self) -> np.ndarray:
        return np.asarray(self._read_states().q, dtype=float)

    def get_ee_pose(self) -> np.ndarray:
        return _tcp_pose_to_matrix(self._read_states().tcp_pose)

    # ----------------------------------------------------------------- motion
    def move_joints(
        self,
        joints: Sequence[float],
        speed_factor: float = 0.05,
        confirm: bool = True,
        state_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        robot = self._require_robot()
        target = np.asarray(joints, dtype=float)
        if target.shape != (self.num_joints,):
            raise ValueError(
                f"Flexiv expects {self.num_joints} joint angles, got shape {target.shape}"
            )
        scale = float(np.clip(speed_factor, 0.01, 1.0))
        zeros = [0.0] * self.num_joints
        max_vel = [self.joint_max_vel * scale] * self.num_joints
        max_acc = [self.joint_max_acc * scale] * self.num_joints

        self._set_mode(flexivrdk.Mode.NRT_JOINT_POSITION)
        robot.SendJointPosition(list(target), zeros, zeros, max_vel, max_acc)

        start = time.monotonic()
        while True:
            if robot.fault():
                raise RuntimeError("Fault occurred on robot server during move_joints")
            if state_callback is None:
                q = np.asarray(self._read_states().q, dtype=float)
            else:
                # The motion loop owns the RDK state buffer; replay receives the
                # same sample instead of reading it concurrently from another thread.
                state = self.get_state()
                q = np.asarray(state["q"], dtype=float)
                state_callback(state)
            if np.max(np.abs(q - target)) < JOINT_TOLERANCE_RAD:
                return
            if time.monotonic() - start > self.move_timeout_s:
                robot.Stop()
                raise TimeoutError(f"move_joints timed out after {self.move_timeout_s:.1f}s")
            time.sleep(0.05)

    def move_ee_pose(
        self,
        pose: np.ndarray,
        duration_s: float = 5.0,
        confirm: bool = True,
    ) -> None:
        """Move TCP to an absolute pose (world frame).

        Uses the RDK world frame. duration_s affects the timeout only, not
        trajectory duration. Commands use the SDK's velocity/acceleration defaults.
        """
        robot = self._require_robot()
        target = _matrix_to_tcp_pose(np.asarray(pose, dtype=float))

        self._set_mode(flexivrdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        robot.SetForceControlAxis([False] * 6)

        timeout = max(self.move_timeout_s, float(duration_s) * 3.0)
        start = time.monotonic()
        while True:
            if robot.fault():
                raise RuntimeError("Fault occurred on robot server during move_ee_pose")
            elapsed = time.monotonic() - start
            if elapsed <= timeout:
                robot.SendCartesianMotionForce(target)
            states = self._read_states()
            cur = list(states.tcp_pose)
            pos_err = float(np.linalg.norm(np.subtract(cur[:3], target[:3])))
            quat_dot = abs(sum(c * t for c, t in zip(cur[3:7], target[3:7])))
            if pos_err < POS_TOLERANCE_M and quat_dot > QUAT_TOLERANCE_DOT:
                return
            if elapsed > timeout:
                normalized_dot = quat_dot / (np.linalg.norm(cur[3:7]) * np.linalg.norm(target[3:7]))
                angle_err_deg = float(np.degrees(2.0 * np.arccos(np.clip(normalized_dot, 0.0, 1.0))))
                last_q = np.round(states.q, 6).tolist()
                last_velocity = np.round(states.tcp_vel, 6).tolist()
                last_wrench = np.round(states.ext_wrench_in_world, 6).tolist()
                robot.Stop()
                raise TimeoutError(
                    f"move_ee_pose timed out after {timeout:.1f}s; "
                    f"last observed position error={pos_err * 1000.0:.3f} mm, "
                    f"orientation error={angle_err_deg:.3f} deg\n"
                    f"Command TCP [x y z qw qx qy qz]: {np.round(target, 6).tolist()}\n"
                    f"Last TCP [x y z qw qx qy qz] (m, unit quaternion): {np.round(cur, 6).tolist()}\n"
                    f"Last TCP velocity in world [vx vy vz wx wy wz] (m/s, rad/s): {last_velocity}\n"
                    f"Last estimated external wrench in world [Fx Fy Fz Mx My Mz] (N, Nm): {last_wrench}\n"
                    f"Last joints [rad]: {last_q}"
                )
            time.sleep(0.05)

    def go_home(self) -> None:
        self._set_mode(flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION)
        robot = self._require_robot()
        robot.ExecutePrimitive("Home", {})
        start = time.monotonic()
        while not robot.primitive_states().get("reachedTarget", False):
            if robot.fault():
                robot.Stop()
                raise RuntimeError("Fault during Home")
            if time.monotonic() - start > self.move_timeout_s:
                robot.Stop()
                raise TimeoutError("Home timed out")
            time.sleep(0.1)

    def move_joints_relative(
        self,
        deltas: Sequence[float],
        speed_factor: float = 0.05,
        confirm: bool = True,
    ) -> None:
        target = self.get_joint_angles() + np.asarray(deltas, dtype=float)
        self.move_joints(target, speed_factor=speed_factor, confirm=confirm)

    def stop(self) -> None:
        if self._robot is not None:
            self._robot.Stop()

    # ---------------------------------------------------------------- gripper
    def _ensure_gripper(self) -> Any:
        if self.gripper is None:
            raise NotImplementedError("FlexivRobot created without gripper support")
        if self._gripper is None:
            gripper = flexivrdk.Gripper(self._require_robot())
            gripper.Enable(self.gripper)
            self._gripper = gripper
        return self._gripper

    def _gripper_max_width(self) -> float:
        gripper = self._ensure_gripper()
        return float(gripper.params().max_width)

    def move_gripper(self, width: float, **kwargs: Any) -> None:
        gripper = self._ensure_gripper()
        gripper.Move(float(width), self.gripper_velocity, self.gripper_force_limit)
        self._wait_gripper()

    def move_gripper_state(self, state: float, **kwargs: Any) -> None:
        """state: 0.0 = fully closed, 1.0 = fully open."""
        self.move_gripper(float(np.clip(state, 0.0, 1.0)) * self._gripper_max_width())

    def open_gripper(self, **kwargs: Any) -> None:
        self.move_gripper(self._gripper_max_width())

    def close_gripper(self, **kwargs: Any) -> None:
        self.move_gripper(0.0)

    def _wait_gripper(self, timeout_s: float = 10.0) -> None:
        gripper = self._ensure_gripper()
        start = time.monotonic()
        time.sleep(0.2)
        while True:
            if not gripper.states().is_moving:
                return
            if time.monotonic() - start > timeout_s:
                gripper.Stop()
                raise TimeoutError(f"gripper move timed out after {timeout_s:.1f}s")
            time.sleep(0.05)

    def get_gripper_state(self) -> float | None:
        try:
            gripper = self._ensure_gripper()
            max_width = float(gripper.params().max_width)
            if max_width <= 0.0:
                return None
            return float(np.clip(
                gripper.states().width / max_width, 0.0, 1.0))
        except Exception:
            return None


Robot = FlexivRobot  # alias, consistent with other backends


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Flexiv read-only state check (no motion).")
    parser.add_argument("robot_sn", nargs="?", help="Robot serial number, or set FLEXIV_ROBOT_SN")
    parser.add_argument("--local-ip", default=None, help="Local IPv4 interface whitelist")
    args = parser.parse_args()
    robot = FlexivRobot(robot_sn=args.robot_sn, local_ip=args.local_ip, enable_on_connect=False)
    try:
        robot.connect()
        native = robot._require_robot()
        print("RDK 1.7 connected:", native.connected())
        print("Robot software:", native.info().software_ver)
        print("Operational:", native.operational(), "Fault:", native.fault())
        print("q [rad]:", robot.get_joint_angles())
        print("TCP pose in world [m, wxyz]:", robot.get_state()["tcp_pose"])
    finally:
        robot.disconnect()
