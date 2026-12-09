"""Track the same physical opening from survey to insertion using the table board."""

import cv2
import numpy as np

from checker_camera_n27 import CheckerDetector


class RimRegistration:
    def __init__(self, view, image, opening):
        self.detector = CheckerDetector(view.K, view.D)
        board = self.board_pose(image)
        world_board = view.world_camera @ board
        center = np.asarray(opening["center_m"])
        side = np.asarray(opening["axis"])
        along = np.cross(side, view.normal)
        self.center = np.linalg.solve(world_board, np.r_[center, 1.])[:3]
        self.axes = world_board[:3, :3].T @ np.column_stack((side, along))
        self.resolution_mm = .4
        self.patterns = {}
        for name, x_range, y_range, search_x, search_y in (
            ("front", (-24, 24), (-26, -16), 13, 6),
            ("left", (-29, -14), (-26, 15), 8, 8),
            ("right", (14, 29), (-26, 15), 8, 8),
        ):
            x, y = np.meshgrid(np.arange(*x_range, self.resolution_mm),
                               np.arange(*y_range, self.resolution_mm))
            points = self.center + .001 * (np.stack((x, y), axis=-1) @ self.axes.T)
            patch = self.rectify(view, image, board, points)
            reference = patch[search_y:-search_y, search_x:-search_x]
            if np.std(reference) < 2.:
                raise ValueError(f"The survey has insufficient contrast on the {name} rim.")
            self.patterns[name] = (points, reference, search_x, search_y)

    def board_pose(self, image):
        raw = self.detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if raw is None or raw[-1] > .5:
            raise ValueError("The table fiducials are not stable enough to reference the opening.")
        rvec, tvec = raw[:2]
        result = np.eye(4)
        result[:3, :3] = cv2.Rodrigues(rvec)[0]
        result[:3, 3] = tvec.ravel()
        return result

    @staticmethod
    def rectify(view, image, board, points):
        xyz = np.ascontiguousarray(points.reshape(-1,3) @ board[:3,:3].T + board[:3,3])
        projected = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                                      view.K, view.D)[0].reshape(*points.shape[:2],2)
        if (np.any(projected < 3) or
                np.any(projected > [image.shape[1]-4, image.shape[0]-4])):
            raise ValueError("Part of the reference rim is outside the camera view.")
        pixels = cv2.remap(image, projected.astype(np.float32), None, cv2.INTER_LINEAR)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return gray - cv2.GaussianBlur(gray, (0,0), 2.)

    def locate(self, view, image):
        board = self.board_pose(image)
        shifts = {}
        confidence = {}
        for name, (points, reference, search_x, search_y) in self.patterns.items():
            patch = self.rectify(view, image, board, points)
            scores = cv2.matchTemplate(patch, reference, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            if not (0 < x < scores.shape[1]-1 and 0 < y < scores.shape[0]-1):
                raise ValueError(f"The {name} rim moved outside its verification window.")

            def fraction(left, mid, right):
                curvature = left - 2 * mid + right
                return .5 * (left-right)/curvature if curvature < -1.e-5 else 0.

            dx = x - search_x + fraction(scores[y,x-1], peak, scores[y,x+1])
            dy = y - search_y + fraction(scores[y-1,x], peak, scores[y+1,x])
            scores[max(y-2,0):y+3,max(x-2,0):x+3] = -1
            gap = peak - float(scores.max())
            minimum_peak = .63 if name == "front" else .65
            minimum_gap = .035 if name == "front" else .12
            if peak < minimum_peak or gap < minimum_gap:
                raise ValueError(f"The {name} rim did not match its survey appearance.")
            shifts[name] = .001 * self.resolution_mm * np.array([dx,dy])
            confidence[name] = [peak,gap]

        left, right, front = (shifts[name] for name in ("left","right","front"))
        lateral = .5 * (left[0] + right[0])
        if (np.linalg.norm(left-right) > .00075
                or abs(front[0]-lateral) > .0008
                or max(abs(front[1]-left[1]), abs(front[1]-right[1])) > .00075):
            raise ValueError("The two walls and front rim disagree on the opening location.")
        shift = np.array([lateral, front[1]])
        world_board = view.world_camera @ board
        local = self.center + self.axes @ shift
        target = world_board[:3,:3] @ local + world_board[:3,3]
        side = world_board[:3,:3] @ self.axes[:,0]
        side -= view.normal * (side @ view.normal)
        side /= np.linalg.norm(side)
        return target, side, {"rim_shift_mm":(1000*shift).tolist(), "rim_match":confidence}
