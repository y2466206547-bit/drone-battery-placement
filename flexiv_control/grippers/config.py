"""Shared CLI options for an optional external gripper."""

USB_OPTIONS = {
    "gripper_serial_port": ("port", str, None),
    "gripper_slave_id": ("slave_id", int, 9),
    "gripper_baudrate": ("baudrate", int, 115200),
    "gripper_open_position": ("open_position", int, 0),
    "gripper_closed_position": ("closed_position", int, 255),
    "gripper_usb_max_width_m": ("max_width_m", float, .085),
    "gripper_usb_speed": ("speed", int, 30),
    "gripper_usb_force": ("force", int, 20),
    "gripper_usb_timeout_s": ("timeout_s", float, 15.0),
}


def add_gripper_arguments(parser):
    parser.add_argument("--gripper-backend", choices=("native", "usb_modbus"), default="native",
                        help="Keep the robot's existing gripper driver, or use independent USB/RS-485.")
    for name, (_, value_type, default) in USB_OPTIONS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=value_type, default=default,
                            help="USB Modbus option (speed/force and position endpoints are raw 0..255).")


def gripper_kwargs_from_args(args):
    backend = getattr(args, "gripper_backend", "native")
    if backend == "native":
        return {}
    return {"gripper_backend": backend, **{name: getattr(args, name, default)
            for name, (_, _, default) in USB_OPTIONS.items()}}
