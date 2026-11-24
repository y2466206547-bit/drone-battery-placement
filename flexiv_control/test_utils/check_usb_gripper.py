"""USB gripper only: read by default; activation/motion must be explicitly requested."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grippers.config import USB_OPTIONS, add_gripper_arguments
from grippers.robotiq_modbus import RobotiqModbusGripper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_gripper_arguments(parser)
    parser.add_argument("--activate", action="store_true", help="Explicit activation may move the fingers.")
    parser.add_argument("--state", type=float, help="Explicit opening command: 0 closed, 1 open.")
    parser.add_argument("--reconnect-delay", type=float, help="Disconnect and wait this many seconds before reconnecting.")
    args = parser.parse_args()
    if args.reconnect_delay is not None and not 0 <= args.reconnect_delay <= 120:
        parser.error("--reconnect-delay must be in [0,120].")
    if args.state is not None and not 0 <= args.state <= 1:
        parser.error("--state must be in [0,1].")
    gripper = RobotiqModbusGripper(**{dest: getattr(args, name) for name, (dest, _, _) in USB_OPTIONS.items()})
    def report(stage):
        status = gripper.read_status()
        print(json.dumps({"stage": stage, "ready": status.ready, **asdict(status)}), flush=True)
        return status
    try:
        gripper.connect()
        report("connected_read_only")
        if args.activate:
            gripper.activate()
            report("explicit_activation")
        if args.reconnect_delay is not None:
            gripper.disconnect()
            time.sleep(args.reconnect_delay)
            gripper.connect()
            report("reconnected_read_only")
            # Observe whether communication recovers without any register writes.
            for _ in range(10):
                time.sleep(.1)
                status = gripper.read_status()
                if status.ready:
                    break
            report("after_read_only_polling")
        if args.state is not None:
            print(json.dumps(gripper.move_state(args.state)), flush=True)
            report("after_explicit_move")
    finally:
        gripper.disconnect()


if __name__ == "__main__":
    main()
