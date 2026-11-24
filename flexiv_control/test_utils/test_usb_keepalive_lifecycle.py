"""USB keepalive covers slow arm connection and motion, without hardware."""
import threading
import time
import unittest
from unittest.mock import Mock
from robots.with_gripper import RobotWithGripper


class KeepaliveLifecycleTests(unittest.TestCase):
    def test_reads_during_arm_connect_motion_and_idle(self):
        arm, gripper = Mock(), Mock()
        polled = threading.Event()
        gripper.read_status.side_effect = lambda: polled.set()
        def await_poll(*args, **kwargs):
            polled.clear()
            self.assertTrue(polled.wait(1), 'No keepalive while arm blocked')
        arm.connect.side_effect = await_poll
        arm.move_joints.side_effect = await_poll
        robot = RobotWithGripper(arm, gripper)
        robot.connect()
        try:
            robot.move_joints([0] * 7)
            await_poll()
            robot.check_gripper_connection()
            gripper.activate.assert_not_called()
            gripper.move_state.assert_not_called()
        finally:
            robot.disconnect()
        polled.clear()
        self.assertFalse(polled.wait(.25), 'Polling continued after disconnect')
        gripper.disconnect.assert_called_once()

    def test_poll_failure_prevents_next_motion(self):
        arm, gripper = Mock(), Mock()
        failed = threading.Event()
        def read():
            failed.set()
            raise OSError('USB disconnected')
        gripper.read_status.side_effect = read
        robot = RobotWithGripper(arm, gripper)
        robot.connect()
        try:
            self.assertTrue(failed.wait(1))
            deadline = time.monotonic() + 1
            while True:
                try:
                    robot.check_gripper_connection()
                except RuntimeError:
                    break
                if time.monotonic() >= deadline:
                    self.fail('Background failure was not propagated')
                time.sleep(.001)
            with self.assertRaisesRegex(RuntimeError, 'polling failed'):
                robot.move_gripper_state(0)
            with self.assertRaisesRegex(RuntimeError, 'polling failed'):
                robot.move_joints([0] * 7)
            arm.move_joints.assert_not_called()
            gripper.move_state.assert_not_called()
        finally:
            robot.disconnect()

    def test_failed_arm_connect_cleans_up_poller(self):
        arm, gripper = Mock(), Mock()
        arm.connect.side_effect = RuntimeError('arm connection failed')
        robot = RobotWithGripper(arm, gripper)
        with self.assertRaisesRegex(RuntimeError, 'arm connection failed'):
            robot.connect()
        self.assertIsNone(robot._polling)
        gripper.disconnect.assert_called_once()

if __name__ == '__main__':
    unittest.main()
