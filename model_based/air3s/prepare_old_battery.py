"""Record and check old-battery alignment against paired station measurements."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from policy.deployment.hand_eye import from_wxyz, require_horizontal_guide_alignment

LIMITS = Path(__file__).with_name("visual_pregrasp_limits.json")


def solve_contact_pose(reference, contacts, limits):
    """Fit current latch centers to the calibrated pad centers at the closing opening."""
    if any(contacts.get(key) != reference[key] for key in ("capture_id", "middle_rgb_sha256")):
        raise ValueError("Latch measurements must be tied to this station capture")
    if not isinstance(contacts.get("tip_calibration_id"), str) or not contacts["tip_calibration_id"].strip():
        raise ValueError("Identify the fitted printed tips and their contact calibration")
    opening = contacts["contact_position_raw"]
    if type(opening) is not int or not 0 <= opening <= 255:
        raise ValueError("Report the calibrated contact opening in raw gripper units")
    tolerance = float(contacts["max_contact_residual_mm"])
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Specify a positive contact residual limit from the measured pad and latch overlap")

    world = np.asarray([contacts["latch_world_m"][side] for side in ("left", "right")], dtype=float)
    tcp = np.asarray([contacts["tip_tcp_m"][side] for side in ("left", "right")], dtype=float)
    if any(p.shape != (2, 3) or not np.isfinite(p).all() for p in (world, tcp)):
        raise ValueError("Provide finite left and right latch and tip centers in metres")
    forward = np.asarray(reference["guide_forward_world"])
    across = np.cross([0., 0., 1.], forward)
    frame = np.column_stack((across, np.cross(forward, across), forward))
    # Both point pairs must follow the same side convention along tool X.
    if ((world[1] - world[0]) @ across) * (tcp[1, 0] - tcp[0, 0]) <= 0:
        raise ValueError("The two latch and tip sides are reversed or coincident")
    position = (world - tcp @ frame.T).mean(axis=0)
    quaternion = Rotation.from_matrix(frame).as_quat()[[3, 0, 1, 2]]
    pose = np.r_[position, quaternion]
    residual = (tcp @ frame.T + position - world) * 1000.
    if np.max(np.linalg.norm(residual, axis=1)) > tolerance:
        raise ValueError(f"Both pads cannot fit the measured latches: residual {residual.round(2).tolist()} mm")

    return {
        "tcp_world_m_wxyz": pose.tolist(),
        "contact_position_raw": opening,
        "tip_calibration_id": contacts["tip_calibration_id"],
        "contact_residual_world_mm": dict(zip(("left", "right"), residual.tolist())),
        "guide_alignment": require_horizontal_guide_alignment(pose, reference, limits),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Stationary station RGB-D and TCP capture")
    parser.add_argument("lateral_summary", type=Path, help="Paired guide/body midpoint and heading measurements")
    parser.add_argument("--contacts", type=Path, help="Current paired latch measurements and calibrated tip centers")
    parser.add_argument("--output", type=Path, help="Optional destination for offline review")
    args = parser.parse_args()
    capture = args.capture
    evidence = json.loads(args.lateral_summary.read_text())
    frames = [json.loads(line) for line in (capture / "camera.jsonl").read_text().splitlines()]
    samples = evidence["rows"]
    if evidence["capture"] != capture.name or len(frames) != len(samples) or len(samples) < 3:
        raise ValueError("Expected at least three geometry measurements paired with the current capture")
    axes, positions = [], []
    for frame, sample in zip(frames, samples):
        tcp = from_wxyz(frame["tcp_pose_m_wxyz"])
        point = np.asarray(sample["airframe_center_tool_mm"], dtype=float)
        yaw = float(sample["yaw_residual_deg"])
        if point.shape != (3,) or not np.isfinite(point).all() or not np.isfinite(yaw):
            raise ValueError("Invalid paired center or heading measurement")
        axis = tcp[:3, 2].copy()
        axis[2] = 0.
        axis /= np.linalg.norm(axis)
        axes.append(Rotation.from_euler("z", yaw, degrees=True).apply(axis))
        positions.append(tcp[:3, :3] @ (point * .001) + tcp[:3, 3])
    axis = np.mean(axes, axis=0)
    axis /= np.linalg.norm(axis)
    ref = {
        "capture_id": capture.name,
        "middle_rgb_sha256": sha256((capture / "rgb/002.png").read_bytes()).hexdigest(),
        "guide_forward_world": axis.tolist(),
        "guide_datum_world_m": np.median(positions, axis=0).tolist(),
        "datum_type": "Visible symmetric airframe reference for coarse approach",
        "sample_count": len(samples),
    }
    limits = json.loads(LIMITS.read_text())
    checked = [require_horizontal_guide_alignment(frame["tcp_pose_m_wxyz"], ref, limits) for frame in frames]
    ref["measured_checks"] = checked
    ref["closure_geometry_status"] = "current_contacts_measured" if args.contacts else "coarse_guide_only"
    if args.contacts:
        ref["closure_target"] = solve_contact_pose(ref, json.loads(args.contacts.read_text()), limits)
    output = args.output or (capture / "old_battery_preflight.json")
    output.write_text(json.dumps(ref, indent=2) + "\n")
    print(output)
    print(json.dumps(checked[len(checked)//2], indent=2))


if __name__ == "__main__":
    main()
