"""Replay the stopped Air 3S latch alignment using the archived RGB-D frames."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

CAPTURES = {
    "open": "20261204T054518.556667Z/prior_checks/20261204T054027.691341Z",
    "initial_miss_pose_open": "20261204T052153.262780Z",
    "confirmed_closed": "20261204T054518.556667Z",
    "before_pull": "20261204T054918.652626Z/before_pull",
}
HAND_EYE = ("drone-battery-placement/hand-eye-calibration/captures/"
            "flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json")
BUTTONS = {
    "initial_miss_pose_open": ((328, 419), (289, 395, 80, 51)),
    "confirmed_closed": ((328, 425), (313, 408, 50, 36)),
    "before_pull": ((328, 426), (313, 408, 50, 36)),
}
TIPS = {"open": ((214, 388), (465, 389)), "confirmed_closed": ((281, 376), (394, 378))}


def read_json(path):
    return json.loads(path.read_bytes())


def prepare(folder):
    manifest = read_json(folder / "manifest.json")
    if manifest["status"] != "completed" or manifest["saved_pairs"] != 3 or manifest["discarded_tcp_pairs"]:
        raise ValueError(f"Expected three stationary RGB-D and TCP pairs in {folder}")
    rows = [json.loads(line) for line in (folder / "camera.jsonl").read_text().splitlines()]
    if len(rows) != 3:
        raise ValueError(f"Invalid frame count in {folder}")
    depth = []
    for row in rows:
        data = cv2.imread(str(folder / row["depth_file"]), cv2.IMREAD_UNCHANGED)
        if data is None or data.dtype != np.uint16:
            raise ValueError(f"Missing 16-bit depth data in {folder}")
        depth.append(data.astype(float) * row["depth_mm_per_unit"])
    return manifest["devices"], rows, depth


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    root = args.project.resolve()
    sys.path.insert(0, str(root / "LFD"))
    from teaching.check_table_depth import NativeDepthRegion, camera_model, plane_summary, rays_for_pixels

    folder = root / "real_robot_data/commissioning"
    hand_eye = np.array(read_json(root / HAND_EYE)["T_camera_to_gripper"])
    sources = {name: prepare(folder / path) for name, path in CAPTURES.items()}
    reference = sources["confirmed_closed"][0]
    for devices, _, _ in sources.values():
        if (devices["robot"]["tool_readback"] != reference["robot"]["tool_readback"]
                or devices["camera"]["serial"] != reference["camera"]["serial"]
                or devices["camera"]["rgb"] != reference["camera"]["rgb"]):
            raise ValueError("Tool or camera profile changed between reference captures")

    def to_tcp(points):
        return points @ hand_eye[:3, :3].T + 1000. * hand_eye[:3, 3]

    def roi_samples(name, roi):
        devices, _, frames = sources[name]
        camera = devices["camera"]
        color = camera_model(camera["rgb"])
        region = NativeDepthRegion(camera, color, roi)
        return color, [region.points(frame)[0] for frame in frames]

    buttons = {}
    for name, (pixel, roi) in BUTTONS.items():
        color, clouds = roi_samples(name, roi)
        ray = rays_for_pixels([pixel], color)[0]
        samples = []
        for cloud in clouds:
            plane = plane_summary(cloud)
            if plane is None or plane["fraction_within_3mm"] < .62 or plane["optical_axis_z_mm"] is None:
                raise ValueError(f"Could not fit the visible battery tail face in {name}")
            normal = np.array(plane["normal_color"])
            samples.append(to_tcp(ray * plane["optical_axis_z_mm"] * normal[2] / (ray @ normal)).tolist())
        buttons[name] = {"pixel_uv": pixel, "roi_xywh": roi, "samples_mm": samples,
                         "median_tcp_mm": np.median(samples, axis=0).tolist()}

    tip_data = {}
    for name, pixels in TIPS.items():
        measured = []
        for x, y in pixels:
            traces = []
            for size in (7, 11, 15):
                _, clouds = roi_samples(name, (x-size//2, y-size//2, size, size))
                for cloud in clouds:
                    near = cloud[(cloud[:, 2] >= 112) & (cloud[:, 2] <= 180)]
                    if len(near) >= 12:
                        traces.append(np.median(to_tcp(near), axis=0))
            if len(traces) < 6:
                raise ValueError(f"Not enough valid data for the visible tip in {name}")
            measured.append(np.median(traces, axis=0).tolist())
        tip_data[name] = {"pixel_uv": pixels, "median_visible_points_tcp_mm": measured}

    open_tcp = np.array(sources["open"][1][1]["tcp_pose_m_wxyz"])
    closed_tcp = np.array(sources["confirmed_closed"][1][1]["tcp_pose_m_wxyz"])
    tcp_diff = float(np.linalg.norm(open_tcp[:3]-closed_tcp[:3])*1000.)
    if tcp_diff > .5:
        raise ValueError("Tool motion confounds the tip stroke reference")
    diff = np.array(tip_data["confirmed_closed"]["median_visible_points_tcp_mm"]) - tip_data["open"]["median_visible_points_tcp_mm"]
    fit = read_json(folder / CAPTURES["confirmed_closed"] / "fit_summary.json")
    advances = [fit[k][0] for k in ("first_advance_mm_height_change_mm", "second_advance_mm_height_change_mm",
                                     "micro_advance_mm_height_change_mm")]
    outcome = {
        "captures": {name: f"real_robot_data/commissioning/{path}" for name, path in CAPTURES.items()},
        "hand_eye": HAND_EYE, "button_landmark": buttons, "visible_tip_data": tip_data,
        "tip_median_motion_tcp_mm": diff.tolist(), "open_to_closed_tcp_translation_mm": tcp_diff,
        "axial_approach_corrections_mm": advances, "total_tcp_approach_correction_mm": sum(advances),
        "jaw_reference_raw": 151, "closure_evidence": "Operator reported basic bilateral fit and latches pressed; 151 alone does not establish it.",
        "fixture_observation": "Operator reported after the trial that the aircraft was not rigidly fixed and moved during closure and withdrawal.",
        "measurement_scope": "Manually marked visible tip patches and a tail landmark. No direct latch contact points or calibrated opening-dependent contact surfaces.",
    }
    text = json.dumps(outcome, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
