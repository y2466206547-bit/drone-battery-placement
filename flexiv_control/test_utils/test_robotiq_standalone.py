"""Standalone CLI tests; no serial ports or robot connections."""
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
import threading
from unittest.mock import Mock, patch

from grippers.robotiq_modbus import GripperStatus

spec = importlib.util.spec_from_file_location(
    "standalone_robotiq", Path(__file__).resolve().parents[1] / "test_robotiq2f-85.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class StandaloneGripperTests(unittest.TestCase):
    def setUp(self):
        self.driver = Mock(open_position=0, closed_position=255)
        self.driver.read_status.return_value = GripperStatus(1, 3, 0, 3, 0, 0, 0, 0)
        self.driver.move_state.return_value = {"outcome": "reached"}

    def run_cli(self, *args):
        with patch.object(cli, "RobotiqModbusGripper", return_value=self.driver), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.main(["--gripper-serial-port", "/dev/fake-gripper", *args])

    def test_default_reads_only(self):
        self.run_cli()
        self.driver.connect.assert_called_once()
        self.driver.read_status.assert_called_once()
        self.driver.activate.assert_not_called()
        self.driver.move_state.assert_not_called()
        self.driver.stop.assert_not_called()
        self.driver.disconnect.assert_called_once()

    def test_explicit_activation_precedes_motion(self):
        self.run_cli("--activate", "--state", "0.5")
        names = [call[0] for call in self.driver.mock_calls]
        self.assertLess(names.index("activate"), names.index("move_state"))
        self.driver.move_state.assert_called_once_with(.5)

    def test_motion_does_not_auto_activate(self):
        self.run_cli("--gripper-state", "0")
        self.driver.activate.assert_not_called()
        self.driver.move_state.assert_called_once_with(0.)

    def test_failure_disconnects(self):
        self.driver.move_state.side_effect = TimeoutError("no feedback")
        with self.assertRaises(TimeoutError):
            self.run_cli("--state", "1")
        self.driver.disconnect.assert_called_once()

    def test_interactive_commands_and_invalid_input(self):
        with patch("builtins.input", side_effect=["0", "bad", "", "0.5", " 1 ", "q"]):
            self.run_cli("--interactive")
        self.assertEqual([c.args for c in self.driver.move_state.call_args_list], [(0.,), (1.,)])
        self.driver.activate.assert_not_called()
        self.driver.disconnect.assert_called_once()

    def test_interactive_quit_eof_and_interrupt_do_not_move(self):
        for command in ('q', EOFError(), KeyboardInterrupt()):
            self.driver.reset_mock()
            with patch("builtins.input", side_effect=[command]):
                self.run_cli("--interactive")
            self.driver.move_state.assert_not_called()
            self.driver.disconnect.assert_called_once()

    def test_interactive_activation_and_motion_failure(self):
        self.driver.move_state.side_effect = TimeoutError("no feedback")
        with patch("builtins.input", side_effect=['1', '0']), self.assertRaises(TimeoutError):
            self.run_cli("--interactive", "--activate")
        self.driver.activate.assert_called_once()
        self.driver.move_state.assert_called_once_with(1.)
        self.driver.disconnect.assert_called_once()

    def test_interactive_and_state_conflict_before_connect(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli("--interactive", "--state", "1")
        self.driver.connect.assert_not_called()

    def test_keepalive_polls_without_writes_and_stops_before_disconnect(self):
        polled = threading.Event()
        self.driver.read_status.side_effect = lambda: polled.set()
        with cli.keep_status_polling(self.driver, interval_s=.005) as check:
            self.assertTrue(polled.wait(1))
            check()
        calls = self.driver.read_status.call_count
        polled.clear()
        self.assertFalse(polled.wait(.02))
        self.assertEqual(self.driver.read_status.call_count, calls)
        self.driver.move_state.assert_not_called()
        self.driver.activate.assert_not_called()
        self.driver.stop.assert_not_called()

    def test_keepalive_failure_blocks_interactive_command(self):
        failed = threading.Event()
        status = self.driver.read_status.return_value
        def read():
            if threading.current_thread().name == 'robotiq-status-poll':
                failed.set()
                raise IOError('serial disconnected')
            return status
        self.driver.read_status.side_effect = read
        def command(prompt):
            self.assertTrue(failed.wait(1))
            return '0'
        with patch('builtins.input', side_effect=command), self.assertRaisesRegex(RuntimeError, 'polling failed'):
            self.run_cli('--interactive')
        self.driver.move_state.assert_not_called()
        self.driver.disconnect.assert_called_once()

    def test_bad_state_rejected_before_connect(self):
        for value in ("nan", "inf", "-0.1", "1.1"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                self.run_cli("--state", value)
        self.driver.connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
