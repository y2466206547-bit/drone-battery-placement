"""Preview or return to the start joint pose of a saved Flexiv demonstration."""

import argparse
import ipaddress
import json
import math
import signal
import sys
import time
from pathlib import Path

from .check_timing import read_stream


DEMONSTRATIONS = Path(__file__).resolve().parents[1] / "data" / "demonstrations"
SPEED = math.radians(5)
ACCELERATION = math.radians(10)
JOINT_TOLERANCE = math.radians(0.5)


def finite_vector(values, size, field):
    if len(values) != size or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{field} must contain {size} finite values")
    return list(values)


def load_reference(episode, at_seconds):
    candidates = [episode] if episode is not None else sorted(DEMONSTRATIONS.iterdir(), reverse=True)
    for candidate in candidates:
        manifest_path = candidate / "manifest.json"
        if episode is None and not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["status"] == "completed" and manifest["simulated"] is False
                and manifest.get("data_role") != "commissioning"):
            rows, _ = read_stream(candidate, "robot", manifest)
            start_ns = manifest["start_monotonic_ns"]
            if at_seconds > (manifest["end_monotonic_ns"] - start_ns) / 1e9:
                raise ValueError("--at-seconds is outside the demonstration")
            target_ns = start_ns + round(at_seconds * 1e9)
            row = next((row for row in rows if row["t_ns"] >= target_ns), None)
            if row is None:
                raise ValueError("There is no robot sample at or after the selected time")
            if row["fault"] or not row["estop_released"]:
                raise ValueError("The reference sample reports a robot fault or engaged E-stop")
            joints = finite_vector(row["q_rad"], 7, "reference q_rad")
            tcp = finite_vector(row["tcp_pose_m_wxyz"], 7, "reference TCP")
            return candidate, (row["t_ns"] - start_ns) / 1e9, manifest["devices"]["robot"]["model"], joints, tcp
    raise ValueError("Select a completed, real demonstration containing robot telemetry")


def joint_error(joints, target):
    return max(abs(current - desired) for current, desired in zip(joints, target))


def report_error(states, target, tcp):
    joints = finite_vector(states.q, 7, "live joint positions")
    current_tcp = finite_vector(states.tcp_pose, 7, "live TCP")
    position_error_mm = 1000 * math.dist(current_tcp[:3], tcp[:3])
    left, right = current_tcp[3:], tcp[3:]
    left_norm, right_norm = math.hypot(*left), math.hypot(*right)
    if not (0.99 <= left_norm <= 1.01 and 0.99 <= right_norm <= 1.01):
        raise ValueError("Live and reference TCP orientations must be unit quaternions")
    cosine = abs(sum(a * b for a, b in zip(left, right))) / (left_norm * right_norm)
    angle_error_deg = math.degrees(2 * math.acos(min(1.0, cosine)))
    print(f"Joint max error {math.degrees(joint_error(joints, target)):.2f} deg, "
          f"TCP error {position_error_mm:.1f} mm / {angle_error_deg:.2f} deg", flush=True)


def check_health(robot, expected_mode):
    if not robot.connected() or robot.fault() or not robot.estop_released() or not robot.operational():
        raise RuntimeError("Flexiv must be connected, operational and free of faults with E-stop released")
    if robot.mode() != expected_mode:
        raise RuntimeError(f"Expected Flexiv mode {expected_mode.name}, found {robot.mode().name}")


def check_start(robot, target, max_distance, idle_mode):
    check_health(robot, idle_mode)
    if robot.busy() or not robot.stopped():
        raise RuntimeError("Flexiv must be stationary and idle before returning")
    states = robot.states()
    delta = joint_error(finite_vector(states.q, 7, "live joint positions"), target)
    if delta > max_distance:
        raise ValueError(f"Max joint displacement {math.degrees(delta):.1f} deg exceeds "
                         f"the selected {math.degrees(max_distance):g} deg limit")
    return delta


def move_to_start(robot, target, tcp, max_distance, modes):
    info = robot.info()
    lower = finite_vector(info.q_min, 7, "joint lower limits")
    upper = finite_vector(info.q_max, 7, "joint upper limits")
    if any(not low < value < high for low, value, high in zip(lower, target, upper)):
        raise ValueError("Reference is outside the configured joint range")

    delta = check_start(robot, target, max_distance, modes.IDLE)
    if delta <= JOINT_TOLERANCE:
        print("Already within the start joint tolerance")
        return
    if not sys.stdin.isatty():
        raise RuntimeError("Motion requires confirmation from an interactive terminal")
    if input("Verify the path is clear, then type MOVE to start: ").strip() != "MOVE":
        print("Return cancelled")
        return

    delta = check_start(robot, target, max_distance, modes.IDLE)
    move_mode = modes.NRT_JOINT_POSITION
    try:
        robot.SwitchMode(move_mode)
        check_health(robot, move_mode)
        robot.SendJointPosition(target, [0.0] * 7, [0.0] * 7, [SPEED] * 7, [ACCELERATION] * 7)
        deadline = time.monotonic() + 2 * delta / SPEED + 8
        while time.monotonic() < deadline:
            check_health(robot, move_mode)
            states = robot.states()
            if (robot.stopped() and
                    joint_error(finite_vector(states.q, 7, "live joint positions"), target) <= JOINT_TOLERANCE):
                break
            time.sleep(0.05)
        else:
            raise TimeoutError("Flexiv did not settle at the reference pose in time")
    finally:
        try:
            robot.Stop()
        except RuntimeError as exc:
            raise RuntimeError("RDK stop failed. Check the arm immediately and use the hardware E-stop if needed") from exc

    report_error(robot.states(), target, tcp)
    print("Return complete. Switch to Manual / Free Drive in Elements before recording.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, help="reference episode directory (default: newest completed real demo)")
    parser.add_argument("--at-seconds", type=float, default=0, help="select a reference time since recording start")
    parser.add_argument("--robot-sn", help="Flexiv serial number; omit for an offline reference preview")
    parser.add_argument("--local-ip", action="append", type=ipaddress.IPv4Address, default=[])
    parser.add_argument("--move", action="store_true", help="request a joint return after interactive confirmation")
    parser.add_argument("--max-joint-distance-deg", type=float, default=15,
                        help="largest allowed start displacement on any joint (default: 15 degrees)")
    args = parser.parse_args()
    if args.move and not args.robot_sn:
        parser.error("--move requires --robot-sn")
    if not math.isfinite(args.at_seconds) or args.at_seconds < 0:
        parser.error("--at-seconds must be finite and nonnegative")
    if not math.isfinite(args.max_joint_distance_deg) or args.max_joint_distance_deg <= 0:
        parser.error("--max-joint-distance-deg must be finite and positive")

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        episode, seconds, model, target, tcp = load_reference(args.episode, args.at_seconds)
        print(f"Reference {episode} at {seconds:.3f} s ({model})", flush=True)
        print("Target joints [deg]", [round(math.degrees(value), 2) for value in target], flush=True)
        if args.robot_sn:
            from flexivrdk import Mode
            from .devices import Flexiv

            arm = Flexiv(args.robot_sn, [str(ip) for ip in args.local_ip])
            if arm.dof != 7 or arm.metadata["model"] != model:
                raise ValueError("Connected robot model or joint count differs from the reference")
            report_error(arm.robot.states(), target, tcp)
            if args.move:
                move_to_start(arm.robot, target, tcp, math.radians(args.max_joint_distance_deg), Mode)
    except KeyboardInterrupt:
        print("Return interrupted", file=sys.stderr)
        return 130
    except (EOFError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Return to start: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
