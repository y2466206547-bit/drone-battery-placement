import argparse
import json
import sys
import time
import threading
from contextlib import nullcontext
from pathlib import Path

import cv2
import cv2.aruco as aruco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = THIS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(1, str(PROJECT_DIR))

from camera_interface import CameraIntrinsics, create_camera
from utils import add_robot_arguments, create_calibration_robot, read_robot_sample


SAVE_ROOT = "captures"
SX, SY = 5, 5
SL, ML = 0.04, 0.03
DICT = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
BOARD = aruco.CharucoBoard((SX, SY), SL, ML, DICT)
MIN_CORNERS = 6
OPENCV_DIST_COEFF_LENGTHS = {4, 5, 8, 12, 14}
BOARD_INFO = THIS_DIR / "hand-eye-info" / "calibration_board.json"
DEFAULT_BOARD_KEY = "charuco_5x5_40mm"


class StationarySamples:
    """Save once per distinct stationary TCP pose, using readbacks around the frame."""

    def __init__(self):
        self.anchor = None
        self.saved_poses = []

    def ready(self, before, after, rvec, tvec, now):
        if rvec is None or np.max(np.abs(before[1] - after[1])) > np.deg2rad(0.05):
            self.anchor = None
            return False
        orientation, _ = cv2.Rodrigues(rvec)
        if self.anchor is None:
            self.anchor = after[1], orientation, tvec, now
            return False
        joints, anchor_orientation, anchor_tvec, start = self.anchor
        if (np.max(np.abs(after[1] - joints)) > np.deg2rad(0.05)
                or np.linalg.norm(cv2.Rodrigues(anchor_orientation.T @ orientation)[0]) > np.deg2rad(0.4)
                or np.linalg.norm(tvec - anchor_tvec) > 0.002):
            self.anchor = after[1], orientation, tvec, now
            return False
        if now - start < 0.8:
            return False
        return all(
            np.linalg.norm(after[0][:3, 3] - pose[:3, 3]) >= 0.01
            or np.linalg.norm(cv2.Rodrigues(pose[:3, :3].T @ after[0][:3, :3])[0]) >= np.deg2rad(3)
            for pose in self.saved_poses
        )


class ContinuousRobotState:
    """Single reader for the UR stream; never reuse a pre-request sample."""

    def __init__(self, robot, timeout_s=5.0):
        self.robot = robot
        self.timeout_s = timeout_s
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.state = None
        self.started_at = float("-inf")
        self.error = None
        self.thread = threading.Thread(target=self._read, name="calibration-ur-state")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        # The backend has bounded read/reconnect timeouts. Join before disconnect.
        self.thread.join()

    def _read(self):
        while not self.stop.is_set():
            started_at = time.monotonic()
            try:
                state = self.robot.get_state()
            except Exception as exc:
                with self.condition:
                    self.error = exc
                    self.condition.notify_all()
                return
            with self.condition:
                self.state = state
                self.started_at = started_at
                self.condition.notify_all()

    def get_state(self):
        requested_at = time.monotonic()
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error is not None or self.started_at >= requested_at,
                timeout=self.timeout_s,
            )
            if self.error is not None:
                raise RuntimeError(f"Robot state reader failed: {self.error}") from self.error
            if not ready:
                raise TimeoutError("Timed out waiting for a fresh robot state.")
            return self.state


def load_board(key, path=BOARD_INFO):
    config = json.loads(Path(path).read_text())[key]
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, config["dictionary"]))
    size = (config["columns"], config["rows"])
    if config["type"] == "charuco":
        board = aruco.CharucoBoard(size, config["square_length_m"], config["marker_length_m"], dictionary)
    elif config["type"] == "apriltag_grid":
        board = aruco.GridBoard(size, config["marker_length_m"], config["marker_separation_m"],
                                dictionary, np.asarray(config["ids"], dtype=np.int32))
    else:
        raise ValueError(f"Unsupported board type: {config['type']}")
    return config, board


def parse_args():
    parser = argparse.ArgumentParser(description="Capture hand-eye calibration board samples.")
    parser.add_argument("--board-key", default=DEFAULT_BOARD_KEY)
    parser.add_argument("--board-info", type=Path, default=BOARD_INFO)
    parser.add_argument("--min-markers", type=int, default=2, help="Minimum tags for an AprilTag grid.")
    parser.add_argument("--camera", default="realsense-d435i")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--warmup-frames", type=int, default=None)
    parser.add_argument("--serial-number", default=None)
    parser.add_argument("--min-corners", type=int, default=MIN_CORNERS)
    parser.add_argument("--auto-stationary", action="store_true",
                        help="Save a pair automatically after a distinct pose remains still")
    parser.add_argument("--max-reprojection-rms-px", type=float,
                        help="Reject board poses whose corner reprojection RMS exceeds this limit")
    add_robot_arguments(parser)
    args = parser.parse_args()
    if (args.max_reprojection_rms_px is not None
            and (not np.isfinite(args.max_reprojection_rms_px) or args.max_reprojection_rms_px <= 0)):
        parser.error("--max-reprojection-rms-px must be positive and finite")
    return args


def camera_kwargs(args):
    camera = args.camera.strip().lower().replace("_", "-")
    kwargs = {
        "serial_number": args.serial_number,
    }

    if camera in {"realsense", "realsense-d435i", "d435i", "rs-d435i"}:
        kwargs.update(
            width=args.width or 1280,
            height=args.height or 720,
            fps=args.fps or 30,
        )
    else:
        if args.width is not None:
            kwargs["width"] = args.width
        if args.height is not None:
            kwargs["height"] = args.height
        if args.fps is not None:
            kwargs["fps"] = args.fps

    if args.warmup_frames is not None:
        kwargs["warmup_frames"] = args.warmup_frames
    return {k: v for k, v in kwargs.items() if v is not None}


def save_dir_for(args):
    if args.save_dir:
        return Path(args.save_dir)
    camera = args.camera.strip().lower().replace("_", "-")
    name = camera if args.robot_type == "franka" else f"{args.robot_type}-{camera}"
    return THIS_DIR / SAVE_ROOT / name


def next_index(save_dir):
    indices = []
    for path in save_dir.glob("pose_*.json"):
        try:
            indices.append(int(path.stem.split("_")[-1]))
        except ValueError:
            pass
    return max(indices, default=-1) + 1


def opencv_camera_params(intrinsics: CameraIntrinsics):
    K = intrinsics.as_matrix()
    coeffs = np.asarray(intrinsics.coeffs, dtype=float).ravel()
    if coeffs.size == 0:
        coeffs = np.zeros(5, dtype=float)
    elif coeffs.size in OPENCV_DIST_COEFF_LENGTHS:
        pass
    elif coeffs.size < 5:
        coeffs = np.pad(coeffs, (0, 5 - coeffs.size))
    elif coeffs.size < 8:
        coeffs = np.pad(coeffs, (0, 8 - coeffs.size))
    else:
        raise ValueError(f"unsupported OpenCV distortion coefficient length: {coeffs.size}")
    return K, coeffs


def T_from_rt(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tvec.ravel()
    return T


def fit_board_pose(object_points, image_points, K, D, vis, max_rms_px):
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, K, D)
    if not ok or tvec[2, 0] <= 0:
        return False, vis, None, None
    if max_rms_px is not None:
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, D)
        residuals = projected.reshape(-1, 2) - image_points.reshape(-1, 2)
        rms = np.sqrt(np.mean(np.sum(residuals**2, axis=1)))
        color = (0, 210, 0) if rms <= max_rms_px else (0, 0, 255)
        cv2.putText(vis, f"Corner RMS {rms:.2f} px", (20, 72), 0, 0.65, color, 2)
        if not np.isfinite(rms) or rms > max_rms_px:
            return False, vis, None, None
    cv2.drawFrameAxes(vis, K, D, rvec, tvec, 0.08)
    return True, vis, rvec, tvec


def grid_checker_corners(gray, object_points, image_points, K, D):
    """Locate the outer checker junctions of a grid whose tag edges touch small squares."""
    object_points = object_points.reshape(-1, 3)
    marker_points = object_points.reshape(-1, 4, 3)
    if len(marker_points) < 4:
        return None
    undistorted = cv2.undistortPoints(image_points.reshape(-1, 1, 2), K, D).reshape(-1, 4, 2)
    homogeneous = np.concatenate((undistorted, np.ones((*undistorted.shape[:2], 1))), axis=-1)
    centers = np.cross(np.cross(homogeneous[:, 0], homogeneous[:, 2]),
                       np.cross(homogeneous[:, 1], homogeneous[:, 3]))
    if np.any(np.abs(centers[:, 2]) < 1e-12):
        return None
    observed = centers[:, :2] / centers[:, 2, None]
    model = marker_points[:, :, :2].mean(axis=1)
    plane_to_image, _ = cv2.findHomography(model, observed, cv2.RANSAC, 2 / K[0, 0])
    if plane_to_image is None:
        return None
    normalized = cv2.perspectiveTransform(object_points[:, :2].reshape(-1, 1, 2), plane_to_image).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    predicted = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    size = np.linalg.norm(image_points.reshape(-1, 4, 2)[:, 1]
                          - image_points.reshape(-1, 4, 2)[:, 0], axis=1)
    radius = int(np.clip(round(float(np.median(size)) * 0.10), 3, 10))
    height, width = gray.shape
    selected = np.all((predicted >= radius + 2) & (predicted < [width - radius - 2, height - radius - 2]), axis=1)
    if selected.sum() < 16:
        return None
    corners = predicted[selected].astype(np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(gray, corners, (radius, radius), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    shift = np.linalg.norm(corners.reshape(-1, 2) - predicted[selected], axis=1)
    if np.count_nonzero(shift <= radius) < 16:
        return None
    return object_points[selected][shift <= radius], corners[shift <= radius]


def estimate_board_pose(image, K, D, min_corners, board=BOARD, board_type="charuco",
                        min_markers=2, max_rms_px=None, checker_junctions=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    vis = image.copy()
    if board_type == "apriltag_grid":
        params = aruco.DetectorParameters()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = aruco.ArucoDetector(board.getDictionary(), params).detectMarkers(gray)
        if ids is None:
            return False, vis, None, None
        selected = np.flatnonzero(np.isin(ids.ravel(), board.getIds()))
        corners = [corners[i] for i in selected]
        ids = ids[selected]
        if len(ids) < max(1, min_markers) or len(np.unique(ids)) != len(ids):
            return False, vis, None, None
        aruco.drawDetectedMarkers(vis, corners, ids)
        object_points, image_points = board.matchImagePoints(corners, ids)
        if checker_junctions:
            matches = grid_checker_corners(gray, object_points, image_points, K, D)
            if matches is None:
                return False, vis, None, None
            object_points, image_points = matches
            for point in image_points.reshape(-1, 2).round().astype(int):
                cv2.circle(vis, tuple(point), 2, (0, 220, 0), -1, cv2.LINE_AA)
        return fit_board_pose(object_points, image_points, K, D, vis, max_rms_px)

    params = aruco.CharucoParameters()
    params.cameraMatrix = K
    params.distCoeffs = D
    detector = aruco.CharucoDetector(board, params)
    ccorners, cids, corners, ids = detector.detectBoard(gray)

    if ids is None or len(ids) == 0:
        return False, vis, None, None

    aruco.drawDetectedMarkers(vis, corners, ids)
    if cids is None or len(cids) < max(4, min_corners):
        return False, vis, None, None
    if board.checkCharucoCornersCollinear(cids):
        return False, vis, None, None

    aruco.drawDetectedCornersCharuco(vis, ccorners, cids)
    object_points, image_points = board.matchImagePoints(ccorners, cids)
    return fit_board_pose(object_points, image_points, K, D, vis, max_rms_px)


def save_sample(save_dir, index, image, rvec, tvec, robot, robot_type,
                board_key=DEFAULT_BOARD_KEY, board_config=None, robot_sample=None):
    T_base_gripper, q = read_robot_sample(robot) if robot_sample is None else robot_sample

    if not cv2.imwrite(str(save_dir / f"image_{index:03d}.png"), image):
        raise OSError("Failed to save calibration image")
    with open(save_dir / f"pose_{index:03d}.json", "w") as f:
        json.dump(
            {
                "time": time.time(),
                "robot_type": robot_type,
                "robot_pose_reference": "configured_TCP",
                "reference_frame": "world",
                "schema_version": 2,
                "board_key": board_key,
                "board_config": board_config if board_config is not None else load_board(board_key)[0],
                "rvec": rvec.ravel().tolist(),
                "tvec_m": tvec.ravel().tolist(),
                "T_board_to_camera": T_from_rt(rvec, tvec).tolist(),
                "T_gripper_to_reference": T_base_gripper.tolist(),
                "q": q.tolist(),
            },
            f,
            indent=2,
        )


def main():
    args = parse_args()
    board_config, board = load_board(args.board_key, args.board_info)
    save_dir = save_dir_for(args)
    save_dir.mkdir(parents=True, exist_ok=True)
    stationary = StationarySamples() if args.auto_stationary else None
    for path in save_dir.glob("pose_*.json"):
        sample = json.loads(path.read_text())
        if sample.get("schema_version") != 2 or sample.get("reference_frame") != "world" or sample.get("robot_type") != "flexiv":
            raise ValueError("Use a new --save-dir for Flexiv world-frame samples; do not append to historical data")
        saved_config = sample.get("board_config") or load_board(DEFAULT_BOARD_KEY)[0]
        if saved_config != board_config:
            raise ValueError("Existing samples use a different board. Choose a new --save-dir.")
        if stationary is not None:
            stationary.saved_poses.append(np.asarray(sample["T_gripper_to_reference"]))
    index = next_index(save_dir)

    with create_calibration_robot(args.robot_type, args.robot_sn, args.local_ip) as robot, \
            (ContinuousRobotState(robot) if args.robot_type == "ur3" else nullcontext(robot)) as state_reader, \
            create_camera(args.camera, **camera_kwargs(args)) as camera:
        intrinsics = camera.get_intrinsics()
        if intrinsics is None:
            raise RuntimeError(f"{args.camera} did not provide color intrinsics.")
        K, D = opencv_camera_params(intrinsics)
        metadata = {"camera": args.camera, "robot_sn": robot.robot_sn,
                    "reference_frame": "world", "intrinsics": intrinsics.to_dict()}
        metadata_path = save_dir / "capture_metadata.json"
        if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
            raise ValueError("Camera settings or robot changed; use a new --save-dir")
        metadata_path.write_text(json.dumps(metadata, indent=2))

        while True:
            if stationary is not None:
                before = read_robot_sample(state_reader)
            frame = camera.capture_frame()
            after = read_robot_sample(state_reader) if stationary is not None else None
            frame_received = time.monotonic()
            image = frame.require_color()
            ok, vis, rvec, tvec = estimate_board_pose(
                image, K, D, args.min_corners, board, board_config["type"], args.min_markers,
                args.max_reprojection_rms_px, board_config.get("checker_junctions", False))

            hint = "s: save  q/esc: quit" if stationary is None else "Auto capture when still  q/esc: quit"
            cv2.putText(vis, hint, (20, 40), 0, 0.8, (0, 255, 255), 2)
            cv2.imshow("charuco", vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            capture = (key == ord("s") and ok if stationary is None
                       else stationary.ready(before, after, rvec, tvec, frame_received))
            if capture:
                try:
                    save_sample(save_dir, index, image, rvec, tvec, state_reader, args.robot_type,
                                args.board_key, board_config, robot_sample=after)
                except (RuntimeError, TimeoutError) as exc:
                    print(f"Sample not saved: {exc}")
                    continue
                print(f"saved {index} -> {save_dir}")
                if stationary is not None:
                    stationary.saved_poses.append(after[0])
                index += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
