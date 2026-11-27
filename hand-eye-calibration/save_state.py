import argparse
import json
import time
from pathlib import Path

import numpy as np

from utils import add_robot_arguments, create_calibration_robot, read_robot_sample


def main():
    parser = argparse.ArgumentParser(description="Save one robot state without moving the robot.")
    add_robot_arguments(parser)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "robot_state.json")
    args = parser.parse_args()
    with create_calibration_robot(args.robot_type, args.robot_sn, args.local_ip) as robot:
        T, q = read_robot_sample(robot)
    data = {
        "time": time.time(),
        "robot_type": args.robot_type,
        "robot_pose_reference": "configured_TCP",
        "reference_frame": "world",
        "q": q.tolist(),
        "q_deg": np.degrees(q).tolist(),
        "T_tcp_to_world": T.tolist(),
        "xyz_m": T[:3, 3].tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2))
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
