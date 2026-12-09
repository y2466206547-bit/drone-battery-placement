import json
from pathlib import Path
import time

import cv2
import numpy as np

from capture import grid_checker_corners, load_board, opencv_camera_params, save_sample
from camera_interface import create_camera
from utils import read_robot_sample


BOARD_KEY = "apriltag_checker_36h11_6x6_55mm"


class CheckerDetector:
    def __init__(self, K, D):
        self.K, self.D = K, D
        self.config, self.board = load_board(BOARD_KEY)
        self.detectors = []
        for constant in (7., 3., 11.):
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            params.adaptiveThreshConstant = constant
            self.detectors.append(cv2.aruco.ArucoDetector(self.board.getDictionary(), params))
        self.clahe = cv2.createCLAHE(2., (8, 8))
        self.cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    def detect(self, gray):
        best = None
        variants = [gray, cv2.dilate(gray, self.cross), cv2.dilate(self.clahe.apply(gray), self.cross)]
        for variant in variants:
            for detector in self.detectors:
                corners, ids, _ = detector.detectMarkers(variant)
                if ids is None:
                    continue
                selected = np.flatnonzero(np.isin(ids.ravel(), self.board.getIds()))
                filtered = ids[selected]
                if len(selected) < 6 or len(np.unique(filtered)) != len(filtered):
                    continue
                object_points, pixels = self.board.matchImagePoints([corners[i] for i in selected], filtered)
                matches = grid_checker_corners(gray, object_points, pixels, self.K, self.D)
                if matches is None:
                    continue
                objects, points = matches
                if len(objects) < 24 or np.any(np.ptp(objects[:, :2], axis=0) < .09):
                    continue
                ok, rvec, tvec = cv2.solvePnP(objects, points, self.K, self.D)
                if not ok or tvec[2, 0] <= 0:
                    continue
                projection = cv2.projectPoints(objects, rvec, tvec, self.K, self.D)[0].reshape(-1, 2)
                rms = float(np.sqrt(np.mean(np.sum((projection - points.reshape(-1, 2)) ** 2, axis=1))))
                if not np.isfinite(rms) or rms > 1.:
                    continue
                if best is None or (len(objects), -rms) > (len(best[2]), -best[-1]):
                    best = rvec, tvec, objects, points, rms
        return best


class CheckerCamera:
    def __init__(self, directory, arm, health_check):
        self.directory = directory
        self.arm = arm
        self.health_check = health_check
        self.camera = create_camera("orbbec-gemini305", width=1280, height=800, fps=10)

    def __enter__(self):
        self.camera.connect()
        try:
            intrinsics = self.camera.get_intrinsics()
            reference = json.loads((self.directory / "capture_metadata.json").read_text())["intrinsics"]
            current = intrinsics.to_dict()
            for key in ("fx", "fy", "cx", "cy", "width", "height", "coeffs"):
                if not np.allclose(reference[key], current[key], atol=1.e-5):
                    raise RuntimeError("Camera intrinsics differ from the ongoing session.")
            self.detector = CheckerDetector(*opencv_camera_params(intrinsics))
        except BaseException:
            self.camera.disconnect()
            raise
        return self

    def __exit__(self, *exc):
        self.camera.disconnect()

    def capture(self, index, target):
        pose_file = self.directory / f"pose_{index:03d}.json"
        image_file = self.directory / f"image_{index:03d}.png"
        if pose_file.exists() or image_file.exists():
            raise FileExistsError("The next image or pose already exists.")
        time.sleep(.8)
        received = []
        deadline = time.monotonic() + 13
        while time.monotonic() < deadline and len(received) < 5:
            self.health_check()
            before = read_robot_sample(self.arm)
            image = self.camera.capture_frame().require_color()
            after = read_robot_sample(self.arm)
            if (np.max(np.abs(before[1]-after[1])) > np.deg2rad(.05)
                    or np.max(np.abs(after[1]-target)) > np.deg2rad(.35)):
                continue
            detected = self.detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            if detected is not None:
                received.append((image, after, detected))
        if len(received) < 2:
            raise RuntimeError("The at-rest view did not yield repeatable high-quality checkerboard observations.")
        candidates = []
        for image, state, detected in received:
            rvec, tvec, objects, pixels, rms = detected
            agreements = sum(
                np.linalg.norm(tvec - other[1]) <= .0015
                and np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(rvec)[0].T @ cv2.Rodrigues(other[0])[0])[0])
                <= np.deg2rad(.4)
                for _, _, other in received
            )
            if agreements >= 2:
                candidates.append((agreements, image, state, detected))
        if not candidates:
            raise RuntimeError("The checkerboard pose did not repeat across stationary frames.")
        _, image, state, detected = max(candidates,
            key=lambda candidate: (candidate[0],len(candidate[-1][2]),-candidate[-1][-1]))
        rvec, tvec, objects, pixels, rms = detected
        save_sample(self.directory, index, image, rvec, tvec, self.arm, "flexiv", BOARD_KEY,
                    self.detector.config, robot_sample=state)
        data = json.loads(pose_file.read_text())
        data["checker_object_points_m"] = objects.reshape(-1, 3).tolist()
        data["checker_image_points_px"] = pixels.reshape(-1, 2).tolist()
        data["checker_reprojection_rms_px"] = rms
        temp = pose_file.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n")
        temp.replace(pose_file)
        print(f"Saved pair {index:03d}: {len(objects)} checker corners, RMS {rms:.3f} px", flush=True)
