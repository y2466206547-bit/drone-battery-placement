"""RDK 1.7 contract checks against the installed official SDK; no hardware calls."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robots.flexiv import flexiv as backend


class Rdk17Tests(unittest.TestCase):
    def setUp(self):
        self.native = Mock(spec=backend.flexivrdk.Robot)
        self.native.fault.return_value = False
        self.native.operational.return_value = True
        state = backend.flexivrdk.RobotStates()
        state.q = [0.] * 7
        state.tcp_pose = [0., 0., 0., 1., 0., 0., 0.]
        self.native.states.return_value = state
        self.constructor = patch.object(backend.flexivrdk, 'Robot', return_value=self.native)
        self.factory = self.constructor.start()
        self.addCleanup(self.constructor.stop)
        self.robot = backend.FlexivRobot(robot_sn='Rizon 4-123456', local_ip='192.168.2.104',
                                         enable_on_connect=False)

    def test_read_only_connection_uses_serial_and_does_not_enable(self):
        self.robot.connect()
        self.factory.assert_called_once_with('Rizon4-123456', ['192.168.2.104'])
        np.testing.assert_allclose(self.robot.get_ee_pose(), np.eye(4))
        self.native.Enable.assert_not_called()
        self.native.ClearFault.assert_not_called()
        self.native.SwitchMode.assert_not_called()
        self.robot.disconnect()
        self.assertIsNone(self.robot._robot)

    def test_missing_serial_fails_before_network(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'serial number'):
                backend.FlexivRobot()
        self.factory.assert_not_called()

    def test_environment_serial_and_all_interfaces(self):
        with patch.dict(os.environ, {'FLEXIV_ROBOT_SN': 'Rizon4-123456'}):
            robot = backend.FlexivRobot(enable_on_connect=False)
        robot.connect()
        self.factory.assert_called_once_with('Rizon4-123456', [])

    def test_failed_fault_clear_never_enables(self):
        self.robot.enable_on_connect = True
        self.native.fault.return_value = True
        self.native.ClearFault.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'cannot be cleared'):
            self.robot.connect()
        self.native.Enable.assert_not_called()

    def test_joint_and_cartesian_commands_use_new_sdk(self):
        self.robot.connect()
        self.robot.move_joints([0.] * 7)
        self.native.SendJointPosition.assert_called_once()
        self.robot.move_ee_pose(np.eye(4))
        self.native.SwitchMode.assert_called_with(backend.flexivrdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        self.native.SetForceControlAxis.assert_called_once_with([False] * 6)
        self.native.SendCartesianMotionForce.assert_called_once_with([0., 0., 0., 1., 0., 0., 0.])

    def test_home_uses_primitive_reached_target_not_busy(self):
        self.robot.connect()
        self.native.primitive_states.side_effect = [{'reachedTarget': False}, {'reachedTarget': True}]
        with patch.object(backend.time, 'sleep'):
            self.robot.go_home()
        self.native.ExecutePrimitive.assert_called_once_with('Home', {})
        self.native.busy.assert_not_called()

    def test_native_gripper_enables_named_configuration_and_uses_params(self):
        self.robot.gripper = 'actual-device-name'
        self.robot.connect()
        gripper = Mock(spec=backend.flexivrdk.Gripper)
        gripper.params.return_value = SimpleNamespace(max_width=.085)
        gripper.states.return_value = SimpleNamespace(width=.0425, is_moving=False)
        with patch.object(backend.flexivrdk, 'Gripper', return_value=gripper):
            self.assertAlmostEqual(self.robot.get_gripper_state(), .5)
            with patch.object(backend.time, 'sleep'):
                self.robot.open_gripper()
        gripper.Enable.assert_called_once_with('actual-device-name')
        gripper.Move.assert_called_once_with(.085, .05, 0.)


if __name__ == '__main__':
    unittest.main()
