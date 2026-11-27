"""Read-only calibration adapter for the sibling Flexiv RDK 1.7 project."""
import sys
from pathlib import Path
import numpy as np

CONTROL_DIR = Path(__file__).resolve().parents[1] / "flexiv_control"

def add_robot_arguments(parser):
    parser.add_argument("--robot-type", choices=("flexiv",), default="flexiv")
    parser.add_argument("--robot-sn", default=None, help="Robot serial number, or FLEXIV_ROBOT_SN")
    parser.add_argument("--local-ip", default=None, help="Local IPv4 interface whitelist")

def create_calibration_robot(robot_type="flexiv", robot_sn=None, local_ip=None):
    if robot_type != "flexiv":
        raise ValueError("Live capture uses the sibling Flexiv backend; historical data remains usable offline")
    if not (CONTROL_DIR / "robot_interface.py").is_file():
        raise FileNotFoundError(f"Missing sibling control project: {CONTROL_DIR}")
    if str(CONTROL_DIR) not in sys.path:
        sys.path.insert(1, str(CONTROL_DIR))
    from robot_interface import create_robot
    return create_robot("flexiv", robot_sn=robot_sn, local_ip=local_ip,
                        gripper=None, enable_on_connect=False)

def read_robot_sample(robot):
    """Return configured TCP pose in RDK world frame and joints from one sample."""
    state = robot.get_state()
    return (np.asarray(state["O_T_EE"], float).reshape(4, 4, order="F"),
            np.asarray(state["q"], float))
