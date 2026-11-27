import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import cv2
from calibration_io import validate_transform

THIS_DIR = Path(__file__).resolve().parent
SAVE_ROOT = "captures"
INFO_DIR = "hand-eye-info"
DEFAULT_CAMERA = "realsense-d435i"
EYE_IN_HAND = True   # False = eye-to-hand (camera fixed, board on gripper)

METHODS = {
    "TSAI":      cv2.CALIB_HAND_EYE_TSAI,
    "PARK":      cv2.CALIB_HAND_EYE_PARK,
    "HORAUD":    cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF":   cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS":cv2.CALIB_HAND_EYE_DANIILIDIS,
}

def invT(T):
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def parse_args():
    parser = argparse.ArgumentParser(description="Solve hand-eye calibration.")
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--robot-type", choices=("franka", "ur3", "flexiv"), default="flexiv")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--eye-in-hand", action=argparse.BooleanOptionalAction, default=EYE_IN_HAND)
    return parser.parse_args()

def camera_slug(camera):
    return camera.strip().lower().replace("_", "-")

def dataset_slug(camera, robot_type):
    camera = camera_slug(camera)
    return camera if robot_type == "franka" else f"{robot_type}-{camera}"

def default_save_dir(camera, robot_type="franka"):
    return THIS_DIR / SAVE_ROOT / dataset_slug(camera, robot_type)

def default_output(camera, robot_type="franka"):
    return THIS_DIR / INFO_DIR / f"{dataset_slug(camera, robot_type)}.json"

def load_pairs(save_dir, eye_in_hand):
    R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
    files = sorted(glob.glob(os.path.join(save_dir, "pose_*.json")))
    if not files:
        raise RuntimeError(f"no pose_*.json in {save_dir}")
    if len(files) < 3:
        raise ValueError("At least three pose pairs are required")
    frames = set()
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        frames.add(d.get("reference_frame", "base"))
        if len(frames) != 1:
            raise ValueError("Cannot mix reference frames in a calibration dataset")
        T_bg = np.array(d["T_gripper_to_reference"] if "T_gripper_to_reference" in d else d["T_base_to_gripper"], float)
        T_cb = np.array(d["T_board_to_camera"] if "T_board_to_camera" in d else d["T_camera_to_board"], float)
        for T in (T_bg, T_cb):
            validate_transform(T)

        if eye_in_hand:
            # gripper-to-base (pose of gripper in base): as stored
            R_g2b.append(T_bg[:3, :3]);  t_g2b.append(T_bg[:3, 3])
        else:
            # eye-to-hand trick: feed base-to-gripper instead
            T_gb = invT(T_bg)
            R_g2b.append(T_gb[:3, :3]);  t_g2b.append(T_gb[:3, 3])

        R_t2c.append(T_cb[:3, :3]);  t_t2c.append(T_cb[:3, 3])
    return R_g2b, t_g2b, R_t2c, t_t2c, files

def residuals(T_x, R_g2b, t_g2b, R_t2c, t_t2c):
    # AX = XB consistency: compare A_i * X vs X * B_i between consecutive pairs
    Ts_bg = [np.block([[R, t.reshape(3,1)],[np.zeros(3),1]]) for R,t in zip(R_g2b, t_g2b)]
    Ts_tc = [np.block([[R, t.reshape(3,1)],[np.zeros(3),1]]) for R,t in zip(R_t2c, t_t2c)]
    errs_r, errs_t = [], []
    for i in range(len(Ts_bg)-1):
        A = invT(Ts_bg[i+1]) @ Ts_bg[i]     # gripper motion
        B = Ts_tc[i+1] @ invT(Ts_tc[i])     # camera motion
        E = invT(A @ T_x) @ (T_x @ B)
        ang = np.arccos(np.clip((np.trace(E[:3,:3]) - 1) / 2, -1, 1))
        errs_r.append(np.degrees(ang))
        errs_t.append(np.linalg.norm(E[:3, 3]))
    return float(np.mean(errs_r)), float(np.mean(errs_t))

def main():
    args = parse_args()
    save_dir = Path(args.save_dir) if args.save_dir else default_save_dir(args.camera, args.robot_type)
    output = Path(args.output) if args.output else default_output(args.camera, args.robot_type)

    R_g2b, t_g2b, R_t2c, t_t2c, files = load_pairs(save_dir, args.eye_in_hand)
    print(f"loaded {len(files)} pose pairs from {save_dir}  (eye_in_hand={args.eye_in_hand})")

    if output.exists():
        raise FileExistsError(f"Result already exists; choose a new --output: {output}")
    results = {}
    for name, m in METHODS.items():
        try:
            R_x, t_x = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=m)
        except cv2.error as exc:
            print(f"Skipping {name}: {exc}")
            continue
        T_x = np.eye(4); T_x[:3,:3] = R_x; T_x[:3,3] = t_x.ravel()
        if not np.isfinite(T_x).all():
            continue
        er, et = residuals(T_x, R_g2b, t_g2b, R_t2c, t_t2c)
        results[name] = (T_x, er, et)
        print(f"  {name:10s}  rot_err={er:6.3f} deg   trans_err={et*1000:6.2f} mm")

    if not results:
        raise RuntimeError("No method produced a finite result")
    best = min(results, key=lambda k: results[k][1] + results[k][2]*100)
    T_x, er, et = results[best]
    key_out = "T_camera_to_gripper" if args.eye_in_hand else "T_camera_to_reference"
    print(f"\nbest method: {best}")
    print(f"{key_out} =\n{T_x}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump({
            "schema_version": 2,
            "transform_convention": "T_source_to_target maps source coordinates into target coordinates",
            "reference_frame": json.loads(Path(files[0]).read_text()).get("reference_frame", "base"),
            "camera": camera_slug(args.camera),
            "robot_type": args.robot_type,
            "eye_in_hand": args.eye_in_hand,
            "method": best,
            key_out: T_x.tolist(),
            "rot_err_deg": er,
            "trans_err_m": et,
            "n_pairs": len(files),
        }, f, indent=2)
    print(f"wrote {output}")

if __name__ == "__main__":
    main()
