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
    add_robot_arguments(parser)
    return parser.parse_args()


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


def estimate_board_pose(image, K, D, min_corners, board=BOARD, board_type="charuco", min_markers=2):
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
        if len(ids) < max(1, min_markers):
            return False, vis, None, None
        aruco.drawDetectedMarkers(vis, corners, ids)
        object_points, image_points = board.matchImagePoints(corners, ids)
        ok, rvec, tvec = cv2.solvePnP(object_points, image_points, K, D)
        if ok:
            cv2.drawFrameAxes(vis, K, D, rvec, tvec, 0.08)
        return bool(ok), vis, rvec, tvec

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
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, K, D)
    if ok:
        cv2.drawFrameAxes(vis, K, D, rvec, tvec, 0.08)
    return bool(ok), vis, rvec, tvec


def save_sample(save_dir, index, image, rvec, tvec, robot, robot_type,
                board_key=DEFAULT_BOARD_KEY, board_config=None):
    T_base_gripper, q = read_robot_sample(robot)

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
    for path in save_dir.glob("pose_*.json"):
        sample = json.loads(path.read_text())
        if sample.get("schema_version") != 2 or sample.get("reference_frame") != "world" or sample.get("robot_type") != "flexiv":
            raise ValueError("Use a new --save-dir for Flexiv world-frame samples; do not append to historical data")
        saved_config = sample.get("board_config") or load_board(DEFAULT_BOARD_KEY)[0]
        if saved_config != board_config:
            raise ValueError("Existing samples use a different board. Choose a new --save-dir.")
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
            frame = camera.capture_frame()
            image = frame.require_color()
            ok, vis, rvec, tvec = estimate_board_pose(
                image, K, D, args.min_corners, board, board_config["type"], args.min_markers)

            cv2.putText(vis, "s: save  q/esc: quit", (20, 40), 0, 1, (0, 255, 255), 2)
            cv2.imshow("charuco", vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord("s") and ok:
                try:
                    save_sample(save_dir, index, image, rvec, tvec, state_reader, args.robot_type,
                                args.board_key, board_config)
                except (RuntimeError, TimeoutError) as exc:
                    print(f"Sample not saved: {exc}")
                    continue
                print(f"saved {index} -> {save_dir}")
                index += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
