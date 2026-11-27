#!/usr/bin/env python3
"""Read the three Robotiq 2F status registers once over a Linux serial port."""

import argparse
import fcntl
import json
import os
import select
import struct
import termios
import time
import tty
from contextlib import contextmanager


READ_FUNCTIONS = (3, 4)
STATUS_ADDRESS = 0x07D0
STATUS_COUNT = 3


def crc16(message):
    crc = 0xFFFF
    for byte in message:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return crc.to_bytes(2, "little")


def read_exact(fd, data, length, deadline):
    while len(data) < length:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            if not data:
                raise TimeoutError("No Modbus reply bytes received within 1 second")
            raise TimeoutError(
                f"Incomplete Modbus reply: received {len(data)} of {length} expected "
                f"bytes ({data.hex(' ')})"
            )
        chunk = os.read(fd, length - len(data))
        if not chunk:
            raise OSError("Serial port closed while reading the Modbus reply")
        data.extend(chunk)


@contextmanager
def serial_port(port):
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = termios.tcgetattr(fd)
        try:
            tty.setraw(fd, termios.TCSANOW)
            settings = termios.tcgetattr(fd)
            settings[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS)
            settings[2] |= termios.CS8 | termios.CLOCAL | termios.CREAD
            settings[4] = settings[5] = termios.B115200
            termios.tcsetattr(fd, termios.TCSANOW, settings)
            termios.tcflush(fd, termios.TCIFLUSH)
            yield fd
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, original)
    finally:
        os.close(fd)


def exchange(fd, request, reply_length, *, byte_count=None):
    frame = request + crc16(request)
    time.sleep(0.002)  # Modbus RTU requires a silent interval between frames.
    if os.write(fd, frame) != len(frame):
        raise OSError("Incomplete Modbus request write")

    slave, function = request[:2]
    deadline = time.monotonic() + 1.0
    reply = bytearray()
    read_exact(fd, reply, 3, deadline)
    if reply[0] != slave or reply[1] not in (function, function | 0x80):
        raise ValueError(f"Unexpected Modbus reply header: {reply.hex(' ')}")
    exception = reply[1] == (function | 0x80)
    if not exception and byte_count is not None and reply[2] != byte_count:
        raise ValueError(f"Expected {byte_count} status bytes, got header {reply.hex(' ')}")
    read_exact(fd, reply, 5 if exception else reply_length, deadline)
    if crc16(reply[:-2]) != reply[-2:]:
        raise ValueError(f"Invalid CRC in Modbus reply: {reply.hex(' ')}")
    if exception:
        raise ValueError(f"Modbus exception 0x{reply[2]:02x} for function {function:02d}")
    return reply[:-2]


def read_status_registers(fd, slave, function=3):
    if function not in READ_FUNCTIONS:
        raise ValueError("Only Modbus read functions 03 and 04 are supported")
    if not 1 <= slave <= 247:
        raise ValueError("Modbus slave ID must be between 1 and 247")
    request = struct.pack(">BBHH", slave, function, STATUS_ADDRESS, STATUS_COUNT)
    status_bytes = STATUS_COUNT * 2
    reply = exchange(fd, request, 5 + status_bytes, byte_count=status_bytes)
    status, _, fault, requested, position, current = reply[3:]
    return {
        "status_byte": f"0x{status:02x}",
        "activation_bit": bool(status & 0x01),
        "gGTO": (status >> 3) & 0x01,
        "gSTA": (status >> 4) & 0x03,
        "gOBJ": (status >> 6) & 0x03,
        "fault_byte": f"0x{fault:02x}",
        "gFLT": f"0x{fault & 0x0F:02x}",
        "requested_position_raw": requested,
        "position_raw": position,
        "current_raw": current,
        "current_mA": current * 10,
    }


def read_status(port, slave, function):
    with serial_port(port) as fd:
        status = read_status_registers(fd, slave, function)
    return {"port": port, "slave": slave, "function": function, **status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Linux serial device path")
    parser.add_argument("--slave", type=int, default=9, help="Modbus slave ID (default: 9)")
    parser.add_argument(
        "--function", type=int, choices=READ_FUNCTIONS, default=3,
        help="read function, 3 for holding registers (default) or 4 for input registers",
    )
    args = parser.parse_args()
    if not 1 <= args.slave <= 247:
        parser.error("--slave must be between 1 and 247")
    try:
        status = read_status(args.port, args.slave, args.function)
    except (OSError, ValueError, termios.error) as error:
        parser.exit(1, f"{args.port}: {error}\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
