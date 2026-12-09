"""Hardware and simulated sources for the demonstration recorder."""

import struct
import time

import cv2
import numpy as np

from .probe_robotiq_2f_status import exchange, read_status_registers


class Flexiv:
    def __init__(self, serial, local_ips):
        import flexivrdk

        self.robot = flexivrdk.Robot(serial, network_interface_whitelist=local_ips, verbose=False)
        if not self.robot.connected():
            raise ConnectionError("Flexiv RDK did not connect")
        info = self.robot.info()
        self.dof = info.DoF_m
        self.metadata = {"model": info.model_name, "rdk": flexivrdk.__version__, "dof": self.dof}

    def read(self):
        if not self.robot.connected():
            raise ConnectionError("Flexiv RDK disconnected")
        states = self.robot.states()
        return {
            "q_rad": list(states.q[:self.dof]),
            "dq_rad_s": list(states.dq[:self.dof]),
            "tcp_pose_m_wxyz": list(states.tcp_pose),
            "tcp_wrench_N_Nm": list(states.ext_wrench_in_tcp),
            "mode": self.robot.mode().name,
            "fault": self.robot.fault(),
            "estop_released": self.robot.estop_released(),
        }


class Robotiq:
    def __init__(self, fd, args):
        self.fd = fd
        self.slave = args.gripper_slave
        self.speed = args.gripper_speed
        self.force = args.gripper_force
        self.metadata = {
            "port": args.gripper_port, "slave": self.slave, "baud": 115200,
            "open_raw": args.open_position, "close_raw": args.close_position,
            "speed_raw": self.speed, "force_raw": self.force,
        }

    def read(self):
        return read_status_registers(self.fd, self.slave)

    def _write(self, action, position=0):
        # Same FC16 register layout as the project's validated console tool.
        header = struct.pack(">BBHH", self.slave, 16, 0x03E8, 3)
        speed, force = (self.speed, self.force) if action == 0x09 else (0, 0)
        registers = bytes((action, 0, 0, position, speed, force))
        if exchange(self.fd, header + bytes((len(registers),)) + registers, 8) != header:
            raise OSError("Robotiq gave an unexpected write acknowledgement")

    def command(self, action, target):
        state = self.read()
        if action == "activate":
            activation_faults = {"0x00", "0x05", "0x07", "0x09"}
            if state["gFLT"] not in activation_faults:
                raise ValueError(f"Resolve gripper fault {state['gFLT']} before activation")
            if ready_gripper(state) or state["gSTA"] == 1:
                return "already_active_or_activating"
            self._write(0x00)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                state = self.read()
                if state["gFLT"] not in activation_faults:
                    raise ValueError(f"Gripper reported {state['gFLT']} during reset")
                if not state["activation_bit"] and state["gSTA"] == 0:
                    self._write(0x01)
                    return "acknowledged"
                time.sleep(0.05)
            raise TimeoutError("Gripper did not acknowledge reset")
        if not ready_gripper(state):
            raise ValueError(f"Gripper is not ready (gSTA={state['gSTA']}, gFLT={state['gFLT']})")
        self._write(0x09, target)
        return "acknowledged"


def ready_gripper(state):
    return state["activation_bit"] and state["gSTA"] == 3 and state["gFLT"] == "0x00"


def fields(obj, names):
    return {name: getattr(obj, name) for name in names.split()}


class Orbbec:
    def __init__(self, fps):
        import pyorbbecsdk as ob

        self.ob = ob
        self.context = ob.Context()
        devices = self.context.query_devices()
        matches = [index for index in range(devices.get_count())
                   if "gemini 305" in devices.get_device_name_by_index(index).lower()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one Gemini 305, found {len(matches)}")
        try:
            self.device = devices.get_device_by_index(matches[0])
        except ob.OBError as exc:
            raise RuntimeError(f"Unable to open Gemini 305. Check USB permissions and device use. SDK: {exc}") from exc
        self.pipeline = ob.Pipeline(self.device)
        self.formats = [ob.OBFormat.MJPG, ob.OBFormat.RGB, ob.OBFormat.BGR,
                        ob.OBFormat.YUYV, ob.OBFormat.UYVY]
        colors = self.profiles(ob.OBSensorType.COLOR_SENSOR, self.formats)
        depths = self.profiles(ob.OBSensorType.DEPTH_SENSOR, [ob.OBFormat.Y16])
        pairs = [(color, depth) for color in colors for depth in depths
                 if color.get_fps() == depth.get_fps()]
        if not pairs:
            raise RuntimeError("Camera has no compatible RGB + Y16 profiles with a common FPS")
        color, depth = min(pairs, key=lambda pair: self.profile_score(pair, fps))
        config = ob.Config()
        config.enable_stream(color)
        config.enable_stream(depth)
        config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self.pipeline.enable_frame_sync()
        self.pipeline.start(config)
        try:
            self.metadata = self.calibration(color, depth)
        except BaseException:
            self.close()
            raise

    def profiles(self, sensor, formats):
        profiles = self.pipeline.get_stream_profile_list(sensor)
        return [profiles[index].as_video_stream_profile() for index in range(len(profiles))
                if profiles[index].get_format() in formats]

    def profile_score(self, pair, fps):
        color, depth = pair
        color_area = color.get_width() * color.get_height()
        depth_area = depth.get_width() * depth.get_height()
        return (abs(color.get_fps() - fps), self.formats.index(color.get_format()),
                abs(color_area - 640 * 480), abs(depth_area - 640 * 480))

    def calibration(self, color, depth):
        params = self.pipeline.get_camera_param()
        result = {"model": self.device.get_device_info().get_name(), "depth_aligned_to_color": False}
        for name, profile in (("rgb", color), ("depth", depth)):
            intrinsics = getattr(params, name + "_intrinsic")
            distortion = getattr(params, name + "_distortion")
            result[name] = {
                "profile": {"width": profile.get_width(), "height": profile.get_height(),
                            "fps": profile.get_fps(), "format": profile.get_format().name},
                "intrinsics": fields(intrinsics, "fx fy cx cy width height"),
                "distortion": {**fields(distortion, "k1 k2 k3 k4 k5 k6 p1 p2"),
                               "model": distortion.model.name},
            }
        result["depth_to_color"] = {"rotation": params.transform.rot.tolist(),
                                    "translation_mm": params.transform.transform.tolist()}
        return result

    def read(self):
        frames = self.pipeline.wait_for_frames(150)
        received_ns = time.monotonic_ns()
        if frames is None:
            return None
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if color is None or depth is None:
            return None
        return {
            "received_ns": received_ns,
            "rgb_frame_index": color.get_index(), "depth_frame_index": depth.get_index(),
            "rgb_device_us": color.get_timestamp_us(), "depth_device_us": depth.get_timestamp_us(),
            "rgb_system_us": color.get_system_timestamp_us(),
            "depth_system_us": depth.get_system_timestamp_us(),
            "depth_mm_per_unit": depth.get_depth_scale(),
            "rgb_image": self.color_image(color),
            "depth_image": np.frombuffer(depth.get_data(), dtype="<u2").reshape(
                depth.get_height(), depth.get_width()).copy(),
        }

    def color_image(self, frame):
        data = np.frombuffer(frame.get_data(), dtype=np.uint8)
        height, width = frame.get_height(), frame.get_width()
        fmt = frame.get_format()
        if fmt == self.ob.OBFormat.MJPG:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None or image.shape != (height, width, 3):
                raise ValueError("Unable to decode Gemini color frame")
            return image
        if fmt == self.ob.OBFormat.BGR:
            return data.reshape(height, width, 3).copy()
        conversions = {self.ob.OBFormat.RGB: (3, cv2.COLOR_RGB2BGR),
                       self.ob.OBFormat.YUYV: (2, cv2.COLOR_YUV2BGR_YUYV),
                       self.ob.OBFormat.UYVY: (2, cv2.COLOR_YUV2BGR_UYVY)}
        channels, conversion = conversions[fmt]
        return cv2.cvtColor(data.reshape(height, width, channels), conversion)

    def close(self):
        self.pipeline.stop()


class SimFlexiv:
    metadata = {"model": "simulated", "dof": 7}

    def read(self):
        elapsed = time.monotonic() % 20
        return {"q_rad": [elapsed * 0.01] * 7, "dq_rad_s": [0.01] * 7,
                "tcp_pose_m_wxyz": [0.4, elapsed * 0.001, 0.25, 1, 0, 0, 0],
                "tcp_wrench_N_Nm": [0] * 6, "mode": "SIMULATED_FREE_DRIVE",
                "fault": False, "estop_released": True}


class SimGripper:
    def __init__(self, args):
        self.position = self.target = args.open_position
        self.metadata = {"open_raw": args.open_position, "close_raw": args.close_position}

    def read(self):
        self.position += max(-16, min(16, self.target - self.position))
        return {"activation_bit": True, "gGTO": 1, "gSTA": 3, "gOBJ": 3,
                "gFLT": "0x00", "requested_position_raw": self.target,
                "position_raw": self.position, "current_mA": 0}

    def command(self, _action, target):
        if target is not None:
            self.target = target
        return "acknowledged"


class SimCamera:
    metadata = {"model": "simulated", "depth_aligned_to_color": False}

    def __init__(self, fps):
        self.interval = 1 / fps
        self.index = 0

    def read(self):
        time.sleep(self.interval)
        self.index += 1
        now = time.monotonic_ns()
        return {"received_ns": now, "rgb_frame_index": self.index,
                "depth_frame_index": self.index, "rgb_device_us": now // 1000,
                "depth_device_us": now // 1000, "depth_mm_per_unit": 1.0,
                "rgb_image": np.full((120, 160, 3), self.index % 255, dtype=np.uint8),
                "depth_image": np.full((120, 160), 350, dtype=np.uint16)}
