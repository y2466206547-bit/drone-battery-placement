"""Offline tests for outgoing Flexiv TCP quaternion normalization."""

import ast
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np


class FlexivQuaternionTests(unittest.TestCase):
    def setUp(self):
        # Load only math helpers, without importing the native robot SDK.
        path = Path(__file__).resolve().parents[1] / "robots/flexiv/flexiv.py"
        tree = ast.parse(path.read_text())
        names = {"_rot_to_quat", "_quat_to_rot", "_matrix_to_tcp_pose"}
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.math = {"np": np, "Sequence": Sequence}
        exec(compile(tree, str(path), "exec"), self.math)

    def test_rounded_target_is_normalized_without_changing_position_or_orientation(self):
        pose = np.array([
            [-.9939, -.1014, .0429, -.0501],
            [-.11, .9294, -.3524, -.2516],
            [-.0041, -.3549, -.9349, .5199],
            [0., 0., 0., 1.],
        ])
        original = pose.copy()
        raw = self.math["_rot_to_quat"](pose[:3, :3])
        result = self.math["_matrix_to_tcp_pose"](pose)
        self.assertAlmostEqual(np.linalg.norm(result[3:]), 1., places=14)
        np.testing.assert_array_equal(result[:3], pose[:3, 3])
        np.testing.assert_array_equal(pose, original)
        np.testing.assert_allclose(self.math["_quat_to_rot"](*result[3:]),
                                   self.math["_quat_to_rot"](*raw), atol=1e-14)

    def test_quaternion_order_for_identity_and_half_turns(self):
        for expected in np.eye(4):
            with self.subTest(quaternion=expected):
                pose = np.eye(4)
                pose[:3, :3] = self.math["_quat_to_rot"](*expected)
                result = self.math["_matrix_to_tcp_pose"](pose)
                np.testing.assert_allclose(result[3:], expected, atol=1e-14)

    def test_invalid_quaternion_is_rejected(self):
        for raw in ([0., 0., 0., 0.], [np.nan, 0., 0., 0.], [np.inf, 0., 0., 0.]):
            with self.subTest(raw=raw):
                self.math["_rot_to_quat"] = lambda rotation: raw
                with self.assertRaisesRegex(ValueError, "invalid quaternion"):
                    self.math["_matrix_to_tcp_pose"](np.eye(4))


if __name__ == "__main__":
    unittest.main()
