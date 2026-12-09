#!/usr/bin/env python3
"""Set the position of an empty Robotiq 2F gripper from a Linux terminal."""

import argparse
import select
import struct
import sys
import termios
import time

from probe_robotiq_2f_status import exchange, read_status_registers, serial_port


ACTION_ADDRESS = 0x03E8
RESET = 0x00
ACTIVATE = 0x01
GO_TO = 0x09
POLL_INTERVAL = 0.1
NO_FAULT = "0x00"
ACTIVATION_FAULTS = {NO_FAULT, "0x05", "0x07", "0x09"}
POSITIONS = {"open": 0, "close": 255}
STOP_REASONS = {1: "Contact while opening", 2: "Contact while closing", 3: "Target reached"}


def write_action(fd, slave, action, position=0):
    # The last two bytes set minimum speed and force, with re-grasp disabled.
    registers = bytes((action, 0, 0, position, 0, 0))
    header = struct.pack(">BBHH", slave, 16, ACTION_ADDRESS, len(registers) // 2)
    request = header + bytes((len(registers),)) + registers
    if exchange(fd, request, 8) != header:
        raise ValueError("Gripper did not acknowledge the expected register write")


def is_ready(status):
    return status["activation_bit"] and status["gSTA"] == 3 and status["gFLT"] == NO_FAULT


def wait_for_status(fd, slave, condition, description, allowed_faults):
    deadline = time.monotonic() + 8.0
    while True:
        status = read_status_registers(fd, slave)
        if status["gFLT"] not in allowed_faults:
            raise ValueError(f"Gripper fault {status['gFLT']} while waiting for {description}")
        if condition(status):
            return status
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {description} "
                f"(status {status['status_byte']}, fault {status['gFLT']}, "
                f"position {status['position_raw']}/255)"
            )
        time.sleep(POLL_INTERVAL)


def activate_if_needed(fd, slave):
    status = read_status_registers(fd, slave)
    if status["gFLT"] not in ACTIVATION_FAULTS:
        raise ValueError(f"Gripper fault {status['gFLT']}. Check the fault before moving.")
    if is_ready(status):
        return
    if status["gSTA"] != 1:
        print("Activating gripper. The jaws may move during calibration.", flush=True)
        write_action(fd, slave, RESET)
        wait_for_status(
            fd, slave, lambda status: not status["activation_bit"] and status["gSTA"] == 0,
            "reset", ACTIVATION_FAULTS,
        )
        write_action(fd, slave, ACTIVATE)
    wait_for_status(fd, slave, is_ready, "activation", ACTIVATION_FAULTS)


def move(fd, slave, position):
    activate_if_needed(fd, slave)
    write_action(fd, slave, GO_TO, position)

    def motion_finished(status):
        if not is_ready(status):
            raise ValueError(f"Gripper lost activation (status {status['status_byte']})")
        return (
            status["gGTO"] == 1
            and status["requested_position_raw"] == position
            and status["gOBJ"] in STOP_REASONS
        )

    status = wait_for_status(fd, slave, motion_finished, "jaw motion", {NO_FAULT})
    print(f"{STOP_REASONS[status['gOBJ']]} (raw position {status['position_raw']}/255).")


def run_console(fd, slave):
    status = read_status_registers(fd, slave)
    print(f"Connected. Status {status['status_byte']}, fault {status['gFLT']}.")
    print("Keep hands and objects clear of the jaws. Activation can move them.")
    while True:
        print("Enter open, close, position <0-255>, or quit > ", end="", flush=True)
        while not select.select([sys.stdin], [], [], POLL_INTERVAL)[0]:
            read_status_registers(fd, slave)
        line = sys.stdin.readline()
        command = line.strip().lower()
        if not line or command == "quit":
            return
        if command in POSITIONS:
            move(fd, slave, POSITIONS[command])
            continue
        parts = command.split(maxsplit=1)
        if not parts or parts[0] != "position":
            continue
        try:
            _, value = parts
            position = int(value)
        except ValueError:
            position = -1
        if 0 <= position <= 255:
            move(fd, slave, position)
        else:
            print("Enter an integer position from 0 to 255.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Linux serial device path, such as /dev/ttyUSB0")
    parser.add_argument("--slave", type=int, default=9, help="Modbus slave ID (default: 9)")
    args = parser.parse_args()
    if not 1 <= args.slave <= 247:
        parser.error("--slave must be between 1 and 247")
    if not sys.stdin.isatty():
        parser.error("Run the controller in an interactive terminal")
    try:
        with serial_port(args.port) as fd:
            run_console(fd, args.slave)
    except (OSError, ValueError, termios.error) as error:
        parser.exit(1, f"{args.port}: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nController interrupted. Check the jaw position.\n")


if __name__ == "__main__":
    main()
