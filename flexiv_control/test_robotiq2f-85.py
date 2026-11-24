"""Standalone Robotiq 2F-85 USB/RS-485 control; no robot connection.

Read-only by default. Explicit activation may move the fingers.
Use --interactive for 0=close, 1=open, q=quit (press Enter after each).
"""

import argparse
from dataclasses import asdict
import json

from grippers.config import USB_OPTIONS
from grippers.polling import keep_status_polling
from grippers.robotiq_modbus import RobotiqModbusGripper



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, (_, value_type, default) in USB_OPTIONS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=value_type,
                            default=default, required=name == "gripper_serial_port")
    parser.add_argument("--activate", action="store_true", help="Activate explicitly; fingers may move.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true",
                      help="Interactive commands: 0 close, 1 open, q quit (then Enter).")
    mode.add_argument("--state", "--gripper-state", type=float,
                        help="Opening: 0=closed, 1=open; intermediate values allowed.")
    args = parser.parse_args(argv)
    if args.state is not None and not 0 <= args.state <= 1:
        parser.error("--state must be finite and in [0,1].")
    gripper = RobotiqModbusGripper(**{
        dest: getattr(args, name) for name, (dest, _, _) in USB_OPTIONS.items()
    })

    def report(stage):
        status = gripper.read_status()
        opening = (gripper.closed_position - status.actual_position) / (
            gripper.closed_position - gripper.open_position
        )
        print(json.dumps({"stage": stage, "ready": status.ready,
                          "opening": min(1.0, max(0.0, opening)), **asdict(status)}, indent=2))

    try:
        gripper.connect()
        report("connected")
        if args.activate:
            gripper.activate()
            report("activated")
        if args.state is not None:
            print(json.dumps(gripper.move_state(args.state), indent=2))
            report("after_move")
        if args.interactive:
            print("Commands (then Enter): 0 = close, 1 = open, q = quit.")
            with keep_status_polling(gripper) as check_link:
                while True:
                    try:
                        command = input("gripper> ").strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        print("\nExiting interactive mode.")
                        break
                    check_link()
                    if command == "q":
                        break
                    if not command:
                        continue
                    if command not in {"0", "1"}:
                        print("Invalid command. Enter 0, 1, or q.")
                        continue
                    print(json.dumps(gripper.move_state(float(command)), indent=2))
                    report("after_move")
    finally:
        # The driver stops failed/interrupted activation or motion itself.
        # Read-only inspection must not send stop/activation commands.
        gripper.disconnect()


if __name__ == "__main__":
    main()
