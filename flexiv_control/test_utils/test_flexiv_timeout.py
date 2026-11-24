"""Exercise timeout diagnostics with mocks, without loading the native RDK."""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import test_flexiv


def load_motion_method(clock):
    path = ROOT / "robots/flexiv/flexiv.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlexivRobot")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "move_ee_pose")
    tree.body = [method]
    namespace = {
        "np": np, "time": clock, "POS_TOLERANCE_M": .005, "QUAT_TOLERANCE_DOT": .999,
        "flexivrdk": SimpleNamespace(Mode=SimpleNamespace(NRT_CARTESIAN_MOTION_FORCE="cartesian")),
        "_matrix_to_tcp_pose": lambda pose: [*pose[:3, 3], 1., 0., 0., 0.],
    }
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["move_ee_pose"]


class FlexivTimeoutTests(unittest.TestCase):
    def test_timeout_reports_last_state_and_stops(self):
        clock = Mock()
        clock.monotonic.side_effect = [0., 61.]
        backend = Mock(move_timeout_s=60.)
        native = backend._require_robot.return_value
        native.fault.return_value = False
        backend._read_states.return_value = SimpleNamespace(
            tcp_pose=[.05, 0, 0, np.sqrt(.5), np.sqrt(.5), 0, 0], q=np.arange(7, dtype=float),
            tcp_pose_des=[.02, 0., 0., 1., 0., 0., 0.], tcp_vel=[0.] * 6,
            ext_wrench_in_world=[1., 2., 3., .1, .2, .3])
        with self.assertRaises(TimeoutError) as caught:
            load_motion_method(clock)(backend, np.eye(4))
        message = str(caught.exception)
        self.assertIn("position error=50.000 mm", message)
        self.assertIn("orientation error=90.000 deg", message)
        self.assertIn("Last TCP [x y z qw qx qy qz]", message)
        self.assertIn("Command TCP [x y z qw qx qy qz]: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]", message)
        self.assertIn("Last TCP velocity in world [vx vy vz wx wy wz] (m/s, rad/s): [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]", message)
        self.assertIn("Last estimated external wrench in world [Fx Fy Fz Mx My Mz] (N, Nm): [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]", message)
        self.assertIn("Last joints [rad]: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]", message)
        native.Stop.assert_called_once()
        native.SendCartesianMotionForce.assert_not_called()

    def test_success_path_unchanged(self):
        clock = Mock()
        clock.monotonic.return_value = 0.
        backend = Mock(move_timeout_s=60.)
        backend._require_robot.return_value.fault.return_value = False
        backend._read_states.return_value = SimpleNamespace(tcp_pose=[0., 0., 0., 1., 0., 0., 0.])
        load_motion_method(clock)(backend, np.eye(4))
        backend._require_robot.return_value.Stop.assert_not_called()
        backend._require_robot.return_value.SendCartesianMotionForce.assert_called_once()

    def test_refreshes_same_target_until_arrival(self):
        clock = Mock()
        clock.monotonic.side_effect = [0., 0., .05, .1]
        backend = Mock(move_timeout_s=60.)
        native = backend._require_robot.return_value
        native.fault.return_value = False
        backend._read_states.side_effect = [
            SimpleNamespace(tcp_pose=[x, 0., 0., 1., 0., 0., 0.]) for x in (.03, .01, 0.)]
        load_motion_method(clock)(backend, np.eye(4))
        self.assertEqual(native.SendCartesianMotionForce.call_count, 3)
        for sent in native.SendCartesianMotionForce.call_args_list:
            self.assertEqual(sent.args[0], [0., 0., 0., 1., 0., 0., 0.])
        self.assertEqual(clock.sleep.call_count, 2)
        clock.sleep.assert_called_with(.05)
        native.Stop.assert_not_called()

    def test_no_refresh_after_robot_fault(self):
        clock = Mock()
        clock.monotonic.side_effect = [0., 0.]
        backend = Mock(move_timeout_s=60.)
        native = backend._require_robot.return_value
        native.fault.side_effect = [False, True]
        backend._read_states.return_value = SimpleNamespace(tcp_pose=[.03, 0., 0., 1., 0., 0., 0.])
        with self.assertRaisesRegex(RuntimeError, "Fault occurred"):
            load_motion_method(clock)(backend, np.eye(4))
        native.SendCartesianMotionForce.assert_called_once()

    def test_script_cleans_up_on_motion_timeout(self):
        robot = Mock()
        robot.move_ee_pose.side_effect = TimeoutError("motion timeout")
        with patch.object(test_flexiv, "create_robot", return_value=robot), \
             patch.object(test_flexiv, "print_state"), patch.object(test_flexiv, "print_pose_vector"), \
             patch.object(test_flexiv, "TARGET_JOINTS", None), patch.object(test_flexiv, "TARGET_POSE", np.eye(4)):
            with self.assertRaisesRegex(TimeoutError, "motion timeout"):
                test_flexiv.main([])
        robot.stop.assert_called_once()
        robot.disconnect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
