"""Record Flexiv hand-guided demonstrations with a Robotiq and Gemini 305."""

import argparse
import ipaddress
import json
import os
import queue
import select
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .devices import Flexiv, Orbbec, Robotiq, SimCamera, SimFlexiv, SimGripper, ready_gripper
from .probe_robotiq_2f_status import serial_port


ROOT = Path(__file__).resolve().parents[1]
STREAMS = ("robot", "gripper", "camera")
PHASES = {
    "1": "unlock",
    "2": "extract",
    "3": "place_old",
    "4": "pick_new",
    "5": "align_new",
    "6": "insert_lock",
    "7": "support_release_old",
    "8": "regrasp_old",
}
STALE_NS = 2_000_000_000


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def new_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path.mkdir()
    return path


def write_image(path, image, options):
    if not cv2.imwrite(str(path), image, options):
        raise OSError(f"Failed to write {path}")


class Episode:
    def __init__(self, root, started_ns, simulated, metadata, *, commissioning=False):
        self.path = new_directory(root)
        self.start = started_ns
        self.stop = None
        self.phase = None
        self.counts = dict.fromkeys((*STREAMS, "events"), 0)
        self.manifest = {
            "schema_version": 2, "simulated": simulated, "status": "recording",
            "started_utc": datetime.now(timezone.utc).isoformat(), "start_monotonic_ns": self.start,
            "clock": "host monotonic_ns with separate device clock fields",
            "devices": metadata,
        }
        if commissioning:
            self.manifest["data_role"] = "commissioning"
        write_json(self.path / "manifest.json", self.manifest)
        (self.path / "rgb").mkdir()
        (self.path / "depth").mkdir()
        with ExitStack() as stack:
            self.files = {name: stack.enter_context(
                (self.path / f"{name}.jsonl").open("x", encoding="utf-8", buffering=1))
                for name in self.counts}
            self.event(self.start, "episode_start")
            self.stack = stack.pop_all()

    def append(self, name, row):
        self.files[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.counts[name] += 1

    def event(self, timestamp, event, **details):
        self.append("events", {"t_ns": timestamp, "event": event, **details})

    def sample(self, name, timestamp, payload):
        if timestamp < self.start or (self.stop is not None and timestamp > self.stop):
            return
        row = {"t_ns": timestamp, **payload}
        if name == "camera":
            index = self.counts[name]
            for stream, suffix, options in (
                ("rgb", "jpg", [cv2.IMWRITE_JPEG_QUALITY, 95]),
                ("depth", "png", [cv2.IMWRITE_PNG_COMPRESSION, 1]),
            ):
                relative = f"{stream}/{index:06d}.{suffix}"
                write_image(self.path / relative, row.pop(f"{stream}_image"), options)
                row[f"{stream}_file"] = relative
        self.append(name, row)

    def finalize(self, status, reason=None):
        if status == "completed" and not all(self.counts[name] for name in STREAMS):
            status, reason = "interrupted", "A required stream has no samples"
        finalized_ns = time.monotonic_ns()
        self.stop = self.stop if self.stop is not None else finalized_ns
        try:
            self.event(finalized_ns, "episode_end", capture_end_ns=self.stop, status=status, reason=reason)
        finally:
            self.stack.close()
        self.manifest.update(status=status, reason=reason, end_monotonic_ns=self.stop,
                             finalized_monotonic_ns=finalized_ns, sample_counts=self.counts)
        write_json(self.path / "manifest.json", self.manifest)
        print(f"{status}: {self.path} {self.counts}", flush=True)


class Recorder:
    def __init__(self, args, robot, gripper, camera):
        self.args = args
        self.devices = dict(zip(STREAMS, (robot, gripper, camera)))
        self.samples = queue.Queue(maxsize=256)
        self.errors = queue.SimpleQueue()
        self.commands = queue.Queue(maxsize=1)
        self.pending = None
        self.closing = threading.Event()
        self.latest = {}
        self.episode = None
        self.command_id = 0
        self.commissioning = args.commissioning_seconds is not None
        self.output = ROOT / "data" / ("simulated" if args.mock else "demonstrations")
        if self.commissioning:
            if not args.mock:
                self.output = ROOT.parent / "real_robot_data"
            self.output /= "commissioning"
        self.started_ns = time.monotonic_ns()
        self.intervals = {"robot": 1 / args.robot_hz, "gripper": 1 / args.gripper_hz, "camera": 0}
        self.threads = [threading.Thread(target=self.poll, args=(name,), name=name) for name in STREAMS]

    def send_gripper(self):
        try:
            command = self.commands.get_nowait()
        except queue.Empty:
            return
        sent_ns = time.monotonic_ns()
        if self.closing.is_set():
            return
        try:
            result = self.devices["gripper"].command(command["action"], command["target_raw"])
            error = None
        except (ValueError, OSError) as exc:
            result, error = "failed", str(exc)
        ack_ns = time.monotonic_ns()
        self.samples.put_nowait(("command_result", ack_ns, {
            **command, "command_started_ns": sent_ns, "result": result, "error": error,
        }))

    def poll(self, name):
        device = self.devices[name]
        interval = self.intervals[name]
        try:
            while not self.closing.is_set():
                if name == "gripper" and not self.commissioning:
                    self.send_gripper()
                before = time.monotonic_ns()
                data = device.read()
                after = time.monotonic_ns()
                if data is not None:
                    if name == "camera":
                        timestamp = data["received_ns"]
                    else:
                        timestamp = (before + after) // 2
                        data.update(poll_started_ns=before, poll_received_ns=after)
                    self.samples.put_nowait((name, timestamp, data))
                self.closing.wait(max(0, interval - (after - before) / 1e9))
        except Exception as exc:
            self.errors.put(f"{name}: {type(exc).__name__}: {exc}")
            self.closing.set()

    def consume(self, name, timestamp, data):
        if name == "command_result":
            self.pending = None
            if self.episode and self.episode.start <= data["requested_ns"]:
                self.episode.event(timestamp, "gripper_command_result", **data)
            print(f"Gripper {data['action']}: {data['result']} {data['error'] or ''}", flush=True)
            if data["error"] and self.episode:
                raise RuntimeError(data["error"])
            return
        self.latest[name] = (timestamp, data)
        if self.episode:
            self.episode.sample(name, timestamp, data)

    def check_workers(self):
        try:
            issue = self.errors.get_nowait()
        except queue.Empty:
            return
        raise RuntimeError(issue)

    def health(self, now, require_gripper=True):
        stale = [name for name in STREAMS
                 if now - self.latest.get(name, (0,))[0] > STALE_NS]
        if stale:
            return "Waiting for fresh samples from " + ", ".join(stale)
        if self.commissioning:
            return None
        robot = self.latest["robot"][1]
        if robot["fault"] or not robot["estop_released"]:
            return "Flexiv reports a fault or an engaged emergency stop"
        gripper = self.latest["gripper"][1]
        if require_gripper and not ready_gripper(gripper):
            return f"Gripper not ready (gSTA={gripper['gSTA']}, gFLT={gripper['gFLT']})"
        return None

    def start_episode(self, now):
        issue = self.health(now)
        if issue or self.pending is not None:
            print(issue or "Wait for the pending gripper command", flush=True)
            return
        metadata = {name: dict(device.metadata) for name, device in self.devices.items()}
        metadata["robot"]["requested_hz"] = self.args.robot_hz
        metadata["gripper"]["requested_hz"] = self.args.gripper_hz
        self.episode = Episode(self.output, now, self.args.mock, metadata, commissioning=self.commissioning)
        self.episode.event(now, "initial_gripper_state", **self.latest["gripper"][1])
        print(f"Recording {self.episode.path}", flush=True)

    def finish(self, now, status):
        self.episode.stop = now
        self.episode.event(now, "capture_stop_requested", requested_status=status)
        deadline = time.monotonic() + 2
        while (self.pending is not None or any(self.latest[name][0] < now for name in STREAMS)):
            self.check_workers()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Some streams or a gripper response did not reach the episode end")
            try:
                self.consume(*self.samples.get(timeout=min(remaining, 0.05)))
            except queue.Empty:
                continue
        episode = self.episode
        self.episode = None
        episode.finalize(status)

    def queue_command(self, key, now):
        issue = self.health(now, require_gripper=key != "a")
        if issue or self.pending is not None:
            print(issue or "Wait for the pending gripper command", flush=True)
            return
        action, target = {"a": ("activate", None), "o": ("open", self.args.open_position),
                          "c": ("close", self.args.close_position)}[key]
        if action == "activate":
            if self.episode:
                print("Activate the gripper before starting an episode", flush=True)
                return
            print("Gripper activation may move the fingers", flush=True)
        self.command_id += 1
        details = {"id": self.command_id, "action": action, "target_raw": target, "requested_ns": now}
        if self.episode:
            details["phase"] = self.episode.phase
            self.episode.event(now, "gripper_command", **details)
        self.pending = details
        self.commands.put_nowait(details)

    def handle_key(self, key, now):
        if key == "r" and self.episode is None:
            self.start_episode(now)
        elif key in ("s", "f") and self.episode:
            self.finish(now, "completed" if key == "s" else "operator_failed")
        elif key in ("o", "c", "a"):
            self.queue_command(key, now)
        elif key in PHASES and self.episode:
            self.episode.phase = PHASES[key]
            self.episode.event(now, "phase", phase=self.episode.phase)
            print(f"Phase: {self.episode.phase}", flush=True)

    def run(self, fd):
        reason = "Quit before saving"
        announced_ready = False
        for thread in self.threads:
            thread.start()
        try:
            while True:
                self.check_workers()
                # Limit each drain to keep SSH input responsive during bursts of camera frames.
                for _ in range(32):
                    try:
                        message = self.samples.get_nowait()
                    except queue.Empty:
                        break
                    self.consume(*message)
                now = time.monotonic_ns()
                if self.episode:
                    issue = self.health(now)
                    if issue:
                        raise RuntimeError(issue)
                elif now - self.started_ns > STALE_NS and (
                    any(now - self.latest.get(name, (0,))[0] > STALE_NS for name in STREAMS)
                ):
                    raise TimeoutError(self.health(now))
                if not announced_ready and len(self.latest) == len(STREAMS):
                    if self.commissioning:
                        self.start_episode(now)
                    else:
                        issue = self.health(now)
                        print(issue or "All streams ready. Press r to record.", flush=True)
                    announced_ready = True
                if self.commissioning:
                    if self.episode:
                        end_ns = self.episode.start + self.args.commissioning_seconds * 1_000_000_000
                        if now >= end_ns:
                            self.finish(now, "completed")
                            return
                    self.closing.wait(0.01)
                    continue
                if not select.select([fd], [], [], 0.01)[0]:
                    continue
                raw_key = os.read(fd, 64)
                if raw_key in (b"q", b""):
                    return
                if len(raw_key) == 1:
                    self.handle_key(raw_key.decode("ascii", errors="ignore"), time.monotonic_ns())
        except BaseException as exc:
            reason = str(exc) or type(exc).__name__
            raise
        finally:
            self.closing.set()
            try:
                if self.episode:
                    self.episode.finalize("interrupted", reason)
            finally:
                for thread in self.threads:
                    thread.join()


@contextmanager
def input_keys():
    fd = sys.stdin.fileno()
    if not os.isatty(fd):
        raise ValueError("Run the recorder inside an interactive SSH terminal")
    settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def camera_check(fps):
    camera = Orbbec(fps)
    try:
        output = new_directory(ROOT / "data" / "camera_checks")
        started_ns = time.monotonic_ns()
        frames = []
        while len(frames) < 30 and time.monotonic_ns() - started_ns < 8_000_000_000:
            sample = camera.read()
            if sample is None:
                continue
            for stream, suffix in (("rgb", "jpg"), ("depth", "png")):
                image = sample.pop(f"{stream}_image")
                if not frames:
                    write_image(output / f"{stream}.{suffix}", image, [])
            frames.append(sample)
        write_json(output / "check.json", {"camera": camera.metadata, "frames": frames})
        print(f"Received {len(frames)} RGB-D pairs: {output}", flush=True)
        if len(frames) < 30:
            raise TimeoutError("Camera did not deliver 30 complete frame pairs within 8 seconds")
    finally:
        camera.close()


def bounded_int(low, high):
    def parse(text):
        value = int(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"Expected an integer from {low} to {high}")
        return value
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mock", action="store_true", help="use simulated sensors and gripper")
    modes.add_argument("--check-camera", action="store_true", help="save a Gemini RGB-D preview and timestamps")
    parser.add_argument("--commissioning-seconds", type=bounded_int(1, 60),
                        help="record a timed, read-only commissioning log without terminal controls")
    parser.add_argument("--robot-sn", help="Flexiv serial number from Elements or the hardware label")
    parser.add_argument("--local-ip", action="append", type=ipaddress.IPv4Address, default=[])
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--gripper-slave", type=bounded_int(1, 247), default=9)
    parser.add_argument("--open-position", type=bounded_int(0, 255), default=0)
    parser.add_argument("--close-position", type=bounded_int(0, 255), default=255)
    parser.add_argument("--gripper-speed", type=bounded_int(0, 255), default=0)
    parser.add_argument("--gripper-force", type=bounded_int(0, 255), default=0)
    parser.add_argument("--robot-hz", type=bounded_int(1, 200), default=50)
    parser.add_argument("--gripper-hz", type=bounded_int(2, 50), default=20)
    parser.add_argument("--camera-fps", type=bounded_int(1, 60), default=30,
                        help="preferred camera FPS; the nearest common profile is used")
    args = parser.parse_args()
    if args.check_camera and args.commissioning_seconds is not None:
        parser.error("Choose either camera-only check or three-device commissioning")
    if args.open_position >= args.close_position:
        parser.error("--open-position must be less than --close-position")
    if not (args.mock or args.check_camera or args.robot_sn):
        parser.error("Specify --robot-sn for real capture")

    def interrupted(_signal, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        if args.check_camera:
            camera_check(args.camera_fps)
            return 0
        with ExitStack() as stack:
            fd = stack.enter_context(input_keys()) if args.commissioning_seconds is None else None
            if args.mock:
                robot, gripper, camera = SimFlexiv(), SimGripper(args), SimCamera(args.camera_fps)
            else:
                robot = Flexiv(args.robot_sn, [str(ip) for ip in args.local_ip])
                gripper = Robotiq(stack.enter_context(serial_port(args.gripper_port)), args)
                camera = Orbbec(args.camera_fps)
                stack.callback(camera.close)
            if fd is None:
                print("Waiting for all three streams for read-only commissioning", flush=True)
            else:
                print("r record | s save | f save failed | o open | c close | a activate | 1–8 phase | q quit",
                      flush=True)
            Recorder(args, robot, gripper, camera).run(fd)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Recorder: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
