"""Robotiq 2F Modbus RTU driver. No automatic activation or motion retries."""
from dataclasses import dataclass, asdict
import math
import threading
import time

from grippers.interface import GripperInterface


class GripperNotReadyError(RuntimeError):
    pass


@dataclass(frozen=True)
class GripperStatus:
    activated: int
    activation_status: int
    go_to: int
    object_status: int
    fault: int
    requested_position: int
    actual_position: int
    motor_current_ma: int

    @property
    def ready(self):
        return self.activated == 1 and self.activation_status == 3 and self.fault == 0


def byte_value(value, name):
    number = float(value)
    if not math.isfinite(number) or not number.is_integer() or not 0 <= number <= 255:
        raise ValueError(f"{name} must be an integer raw value in [0,255], not SI units.")
    return int(number)


class RobotiqModbusGripper(GripperInterface):
    def __init__(self, port, slave_id=9, baudrate=115200, open_position=0,
                 closed_position=255, max_width_m=.085, speed=30, force=20,
                 timeout_s=15.0):
        if not port:
            raise ValueError("USB gripper requires gripper_serial_port.")
        if not 1 <= int(slave_id) <= 247 or int(baudrate) <= 0:
            raise ValueError("Invalid Modbus slave ID or baud rate.")
        self.port, self.slave_id, self.baudrate = str(port), int(slave_id), int(baudrate)
        self.open_position = byte_value(open_position, "open_position")
        self.closed_position = byte_value(closed_position, "closed_position")
        if self.open_position >= self.closed_position:
            raise ValueError("open_position must be less than closed_position.")
        self.max_width_m, self.timeout_s = float(max_width_m), float(timeout_s)
        if not all(math.isfinite(v) and v > 0 for v in (self.max_width_m, self.timeout_s)):
            raise ValueError("Width and timeout must be finite and positive.")
        self.speed, self.force = byte_value(speed, "speed"), byte_value(force, "force")
        self._device = None
        self._io_lock = threading.RLock()
        self._command_lock = threading.Lock()
        self._cancel = threading.Event()

    def connect(self):
        with self._io_lock:
            if self._device is not None:
                return
            import minimalmodbus
            import serial

            # Set exclusivity before opening; never share a serial bus with another controller.
            port = serial.Serial(port=None, baudrate=self.baudrate, bytesize=8,
                                 parity="N", stopbits=1, timeout=.5,
                                 write_timeout=.5, exclusive=True)
            try:
                port.port = self.port
                port.open()
                self._device = minimalmodbus.Instrument(port, self.slave_id,
                                                       mode=minimalmodbus.MODE_RTU)
                self.read_status()
            except BaseException:
                port.close()
                self._device = None
                raise

    def disconnect(self):
        self._cancel.set()
        with self._io_lock:
            if self._device is not None:
                try:
                    self._device.serial.close()
                finally:
                    self._device = None

    def _require_device(self):
        if self._device is None:
            raise RuntimeError("USB gripper is not connected.")
        return self._device

    def read_status(self):
        with self._io_lock:
            words = self._require_device().read_registers(2000, 3, functioncode=3)
        data = b"".join(int(word).to_bytes(2, "big") for word in words)
        if len(data) != 6:
            raise RuntimeError("Incomplete Robotiq status response.")
        return GripperStatus(data[0] & 1, (data[0] >> 4) & 3, (data[0] >> 3) & 1,
                             (data[0] >> 6) & 3, data[2] & 15, data[3], data[4], data[5] * 10)

    def require_ready(self):
        state = self.read_status()
        if not state.ready:
            raise GripperNotReadyError(
                f"USB gripper not ready (activation={state.activation_status}, fault=0x{state.fault:02X}). "
                "No activation/reset was sent. Inspect the gripper before explicitly activating it."
            )
        return state

    def get_state(self):
        # Position feedback is useful even before activation; callers can inspect read_status separately.
        raw = self.read_status().actual_position
        return min(1.0, max(0.0, (self.closed_position - raw) /
                            (self.closed_position - self.open_position)))

    def _write(self, action, position=0, speed=None, force=None):
        with self._io_lock:
            self._require_device().write_registers(1000, [action << 8, position,
                ((self.speed if speed is None else speed) << 8) | (self.force if force is None else force)])

    def _wait(self, predicate, activation=False):
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            if self._cancel.is_set():
                raise RuntimeError("USB gripper command cancelled.")
            state = self.read_status()
            if state.fault not in ((0, 5, 7, 9) if activation else (0,)):
                raise RuntimeError(f"Robotiq fault 0x{state.fault:02X}: {asdict(state)}")
            if predicate(state):
                return state
            time.sleep(.05)
        raise TimeoutError("USB gripper command timed out; no automatic retry.")

    def activate(self):
        """Explicit activation may move fingers; never called by connect/get_state/move_state."""
        with self._command_lock:
            initial = self.read_status()
            if initial.ready:
                return initial
            if initial.fault not in (0, 5, 7, 9):
                raise GripperNotReadyError(f"Inspect Robotiq fault 0x{initial.fault:02X} before activation.")
            self._cancel.clear()
            try:
                self._write(0)
                self._wait(lambda s: not s.activated, activation=True)
                self._write(1)
                return self._wait(lambda s: s.ready, activation=True)
            except BaseException:
                self._stop_best_effort()
                raise

    def move_state(self, state, *, speed=None, force=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unknown USB gripper options: {sorted(kwargs)}")
        state = float(state)
        if not math.isfinite(state) or not 0 <= state <= 1:
            raise ValueError("Gripper opening must be finite and in [0,1].")
        speed = self.speed if speed is None else byte_value(speed, "speed")
        force = self.force if force is None else byte_value(force, "force")
        position = int(round(self.closed_position - state * (self.closed_position - self.open_position)))
        with self._command_lock:
            self.require_ready()
            self._cancel.clear()
            try:
                self._write(9, position, speed, force)
                result = self._wait(lambda s: s.ready and s.go_to == 1 and
                                    s.requested_position == position and s.object_status != 0)
                return {"outcome": {1: "contact_opening", 2: "contact_closing", 3: "reached"}[result.object_status],
                        **asdict(result)}
            except BaseException:
                self._stop_best_effort()
                raise

    def stop(self):
        self._cancel.set()
        with self._io_lock:
            if self._device is None:
                return
            state = self.read_status()
            # A stop must never activate an inactive or unready gripper.
            if state.ready and state.go_to:
                self._write(1, state.requested_position)

    def _stop_best_effort(self):
        try:
            self.stop()
        except Exception:
            pass
