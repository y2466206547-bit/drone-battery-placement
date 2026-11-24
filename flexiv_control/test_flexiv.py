"""Flexiv minimal control: move to a specified pose or joint angles.

Edit TARGET_JOINTS / TARGET_POSE below, then run:
    source .venv/bin/activate
    export FLEXIV_ROBOT_SN=Rizon4-123456
    python test_flexiv.py
"""

import argparse
import numpy as np

from robot_interface import create_robot
from grippers.config import add_gripper_arguments, gripper_kwargs_from_args

ROBOT_SN = None  # Or set FLEXIV_ROBOT_SN / --robot-sn
LOCAL_IP = "192.168.2.104"
HOME_POSE=[
      [ 0.0910, -0.9852, -0.1453,  0.2243],
      [-0.9907, -0.0747, -0.1138,  0.1113],
      [ 0.1013,  0.1543, -0.9828,  0.3696],
      [ 0.0000,  0.0000,  0.0000,  1.0000],
  ]

# ---- choose ONE target ----
# 7 joint angles [rad], e.g. [0, -0.5, 0, 1.5, 0, 1.0, 0]; set to None to skip
TARGET_JOINTS = [ 0.3714,  0.4509,  0.4637,  2.5559,  0.2339,  0.385,  -0.9915]
TARGET_JOINTS = None

# 4x4 EE pose in RDK world frame (nested list, row by row); set to None to skip.
# Shortcut: "z+0.05" = raise current pose 5 cm along world z.

TARGET_POSE =[
      [ 0.0910, -0.9852, -0.1453,  0.2243],
      [-0.9907, -0.0747, -0.1138,  0.1113],
      [ 0.1013,  0.1543, -0.9828,  0.3696],
      [ 0.0000,  0.0000,  0.0000,  1.0000],
  ]
# TARGET_POSE =[
#       [ 0.1100, -0.9294,  0.3523,  0.2516],
#       [-0.9939, -0.1014,  0.0429, -0.0501],
#       [-0.0042, -0.3549, -0.9349,  0.5199],
#       [ 0.0000,  0.0000,  0.0000,  1.0000],
#   ]
# TARGET_POSE = [[-0.9939, -0.1014,  0.0429, -0.0501],
#  [-0.11,    0.9294, -0.3524, -0.2516],
#  [-0.0041, -0.3549, -0.9349,  0.5199],
#  [ 0.0,      0.0,      0.0,      1.0    ]]
 
# TARGET_POSE = None

def matrix_to_rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to an axis-angle rotation vector in radians."""
    R = np.asarray(rotation, dtype=float).reshape(3, 3)
    theta = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if theta < 1e-9:
        return np.zeros(3)
    if abs(np.pi - theta) < 1e-4:
        # Recover relative signs using the largest axis component, not always X.
        cos_theta = np.cos(theta)
        i = int(np.argmax(np.diag(R)))
        pivot = np.sqrt(max((R[i, i] - cos_theta) / (1.0 - cos_theta), 0.0))
        axis = (R[:, i] + R[i, :]) / (2.0 * (1.0 - cos_theta) * pivot)
        axis[i] = pivot
        axis /= np.linalg.norm(axis)
        # Just below/above pi, the skew part still determines the overall sign.
        skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.dot(axis, skew) < -1e-12:
            axis = -axis
    else:
        axis = np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
        ) / (2.0 * np.sin(theta))
    return axis * theta


def print_pose_vector(pose: np.ndarray, label: str) -> None:
    print(f"{label} translation [x, y, z] [m]:", pose[:3, 3])
    print(
        f"{label} rotation vector [rx, ry, rz] [rad]:",
        matrix_to_rotation_vector(pose[:3, :3]),
    )


def print_state(robot, tag="") -> None:
    """Print current joint angles and TCP pose (4x4)."""
    np.set_printoptions(precision=4, suppress=True)
    if tag:
        print(f"--- {tag} ---")
    pose = robot.get_ee_pose()
    print("q [rad]:", robot.get_joint_angles())
    print("TCP pose (4x4):\n", pose)
    print_pose_vector(pose, "Current TCP")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-sn", default=ROBOT_SN)
    parser.add_argument("--local-ip", default=LOCAL_IP)
    add_gripper_arguments(parser)
    parser.add_argument("--gripper-state", type=float, help="Optional final gripper opening in [0,1].")
    args = parser.parse_args(argv)
    if args.gripper_state is not None and not 0 <= args.gripper_state <= 1:
        parser.error("--gripper-state must be in [0,1].")
    robot = create_robot("flexiv", robot_sn=args.robot_sn, local_ip=args.local_ip,
                         gripper="robotiq-2f-85" if args.gripper_backend == "usb_modbus" else None,
                         **gripper_kwargs_from_args(args))
    try:
        robot.connect()
        if args.gripper_state is not None:
            robot.require_gripper_ready()
        print_state(robot, "current state")

        if TARGET_JOINTS is not None:
            robot.move_joints(np.asarray(TARGET_JOINTS, dtype=float), speed_factor=0.1)
            print_state(robot, "after joint move")

        if TARGET_POSE is not None:
            if isinstance(TARGET_POSE, str) and TARGET_POSE.startswith("z+"):
                pose = robot.get_ee_pose()
                pose[2, 3] += float(TARGET_POSE[2:])
            else:
                pose = np.asarray(TARGET_POSE, dtype=float).reshape(4, 4)
            print_pose_vector(pose, "Target TCP")
            robot.move_ee_pose(pose, duration_s=5.0)
            print_state(robot, "after pose move")

        if args.gripper_state is not None:
            robot.move_gripper_state(args.gripper_state)
            print("gripper state (0=closed, 1=open):", robot.get_gripper_state())
    finally:
        try:
            robot.stop()
        finally:
            robot.disconnect()


if __name__ == "__main__":
    main()
