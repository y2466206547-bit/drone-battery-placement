from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import gc
import math
import sys
import time
from typing import Any, Mapping, TypeVar

import numpy as np


DEFAULT_CAMERA_TYPE = "realsense-d435i"


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics using image pixel coordinates.

    ``cx``/``cy`` are also exposed as ``ppx``/``ppy`` so this object can be
    passed to RealSense-style code and the spatial helpers in this project.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int | None = None
    height: int | None = None
    coeffs: tuple[float, ...] = ()

    @property
    def ppx(self) -> float:
        return self.cx

    @property
    def ppy(self) -> float:
        return self.cy

    def as_matrix(self) -> np.ndarray:
        K = np.eye(3, dtype=np.float64)
        K[0, 0] = self.fx
        K[1, 1] = self.fy
        K[0, 2] = self.cx
        K[1, 2] = self.cy
        return K

    def to_dict(self) -> dict[str, Any]:
        return {
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "ppx": self.ppx,
            "ppy": self.ppy,
            "width": self.width,
            "height": self.height,
            "coeffs": list(self.coeffs),
        }


@dataclass(frozen=True)
class CameraFrame:
    """One camera sample.

    Color images are BGR arrays by default because the current capture code uses
    OpenCV. Depth images should be raw camera units unless a backend documents
    otherwise; ``depth_scale`` converts raw depth units to meters.
    """

    color: np.ndarray | None = None
    depth: np.ndarray | None = None
    intrinsics: CameraIntrinsics | None = None
    depth_scale: float | None = None
    timestamp_s: float | None = None
    color_format: str = "bgr8"
    camera_type: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def require_color(self) -> np.ndarray:
        if self.color is None:
            raise RuntimeError("This camera frame does not contain a color image.")
        return self.color

    def require_depth(self) -> np.ndarray:
        if self.depth is None:
            raise RuntimeError("This camera frame does not contain a depth image.")
        return self.depth


class CameraInterface(ABC):
    """Abstract camera backend used by the manipulation agent.

    Implementations own device-specific connection and capture logic. Shared
    helpers here keep file output and context-manager behavior consistent across
    RGB-only and RGB-D cameras.
    """

    camera_type = "abstract"

    @abstractmethod
    def connect(self) -> Any:
        """Open the camera connection and return backend-specific state."""

    def disconnect(self) -> None:
        """Close the camera connection."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Return whether the backend currently has an open connection."""

    def __enter__(self) -> "CameraInterface":
        try:
            self.connect()
        except BaseException:
            try:
                self.disconnect()
            except Exception:
                pass
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.disconnect()

    def warmup(self, frames: int) -> None:
        """Drop a number of frames so auto exposure can settle."""
        for _ in range(max(0, int(frames))):
            self._capture_frame()

    def capture_frame(self, warmup_frames: int = 0) -> CameraFrame:
        if warmup_frames:
            self.warmup(warmup_frames)
        return self._capture_frame()

    @abstractmethod
    def _capture_frame(self) -> CameraFrame:
        """Capture one frame without extra warmup."""

    def get_intrinsics(self) -> CameraIntrinsics | None:
        """Return color-camera intrinsics if the backend exposes them."""
        return None

    def capture_rgb(self, warmup_frames: int = 0) -> np.ndarray:
        return self.capture_frame(warmup_frames=warmup_frames).require_color()

    def capture_depth(self, warmup_frames: int = 0) -> np.ndarray:
        return self.capture_frame(warmup_frames=warmup_frames).require_depth()

    def capture_rgbd(self, warmup_frames: int = 0) -> tuple[np.ndarray, np.ndarray]:
        frame = self.capture_frame(warmup_frames=warmup_frames)
        return frame.require_color(), frame.require_depth()

    def save_rgb(self, path: str | Path, warmup_frames: int = 30) -> str:
        frame = self.capture_frame(warmup_frames=warmup_frames)
        return _write_image(path, frame.require_color())

    def save_depth(self, path: str | Path, warmup_frames: int = 30) -> str:
        frame = self.capture_frame(warmup_frames=warmup_frames)
        return _write_image(path, frame.require_depth())

    def save_rgbd(
        self,
        color_path: str | Path,
        depth_path: str | Path,
        warmup_frames: int = 30,
    ) -> tuple[str, str]:
        frame = self.capture_frame(warmup_frames=warmup_frames)
        color_saved = _write_image(color_path, frame.require_color())
        depth_saved = _write_image(depth_path, frame.require_depth())
        return color_saved, depth_saved

    def save_rgbd_timestamped(
        self,
        output_dir: str | Path = "captures",
        warmup_frames: int = 30,
    ) -> tuple[str, str]:
        frame = self.capture_frame(warmup_frames=warmup_frames)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        output_dir = Path(output_dir)
        color_path = output_dir / f"color_{ts}.png"
        depth_path = output_dir / f"depth_{ts}.png"
        color_saved = _write_image(color_path, frame.require_color())
        depth_saved = _write_image(depth_path, frame.require_depth())
        return color_saved, depth_saved


class RealSenseD435iCamera(CameraInterface):
    """Intel RealSense D435i RGB-D camera backend."""

    camera_type = "realsense-d435i"

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        warmup_frames: int = 30,
        serial_number: str | None = None,
        align_depth_to_color: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.warmup_frames = int(warmup_frames)
        self.serial_number = serial_number
        self.align_depth_to_color = align_depth_to_color

        self._rs: Any | None = None
        self.pipeline: Any | None = None
        self.config: Any | None = None
        self.profile: Any | None = None
        self.align: Any | None = None
        self.depth_scale: float | None = None
        self._intrinsics: CameraIntrinsics | None = None

    @property
    def is_connected(self) -> bool:
        return self.pipeline is not None

    def connect(self) -> Any:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError(
                "pyrealsense2 is required for RealSenseD435iCamera. "
                "Install the Intel RealSense Python bindings first."
            ) from exc

        self._rs = rs
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        if self.serial_number:
            self.config.enable_device(self.serial_number)
        self.config.enable_stream(
            rs.stream.color,
            self.width,
            self.height,
            rs.format.bgr8,
            self.fps,
        )
        self.config.enable_stream(
            rs.stream.depth,
            self.width,
            self.height,
            rs.format.z16,
            self.fps,
        )

        self.profile = self.pipeline.start(self.config)
        self.align = rs.align(rs.stream.color) if self.align_depth_to_color else None
        self.depth_scale = self._read_depth_scale(self.profile)
        self._intrinsics = self._read_intrinsics(self.profile, rs.stream.color)
        self.warmup(self.warmup_frames)
        return self.profile

    def disconnect(self) -> None:
        try:
            if self.pipeline is not None:
                self.pipeline.stop()
        finally:
            self.pipeline = None
            self.config = None
            self.profile = None
            self.align = None
            self.depth_scale = None
            self._intrinsics = None

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return self._intrinsics

    def _capture_frame(self) -> CameraFrame:
        if self.pipeline is None:
            raise RuntimeError("RealSense camera is not connected. Call connect() first.")

        frames = self.pipeline.wait_for_frames()
        if self.align is not None:
            frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to capture color and depth frames.")

        color_image = np.asanyarray(color_frame.get_data()).copy()
        depth_image = np.asanyarray(depth_frame.get_data()).astype(np.uint16, copy=True)
        intrinsics = self._intrinsics_from_frame(color_frame) or self._intrinsics

        return CameraFrame(
            color=color_image,
            depth=depth_image,
            intrinsics=intrinsics,
            depth_scale=self.depth_scale,
            timestamp_s=float(color_frame.get_timestamp()) / 1000.0,
            color_format="bgr8",
            camera_type=self.camera_type,
            metadata={
                "color_frame_number": int(color_frame.get_frame_number()),
                "depth_frame_number": int(depth_frame.get_frame_number()),
            },
        )

    @staticmethod
    def _read_depth_scale(profile: Any) -> float | None:
        try:
            return float(profile.get_device().first_depth_sensor().get_depth_scale())
        except RuntimeError:
            return None

    @staticmethod
    def _read_intrinsics(profile: Any, stream: Any) -> CameraIntrinsics | None:
        try:
            video_profile = profile.get_stream(stream).as_video_stream_profile()
            return _realsense_intrinsics_to_camera_intrinsics(
                video_profile.get_intrinsics()
            )
        except RuntimeError:
            return None

    @staticmethod
    def _intrinsics_from_frame(frame: Any) -> CameraIntrinsics | None:
        try:
            return _realsense_intrinsics_to_camera_intrinsics(
                frame.profile.as_video_stream_profile().get_intrinsics()
            )
        except RuntimeError:
            return None


class OrbbecGeminiCamera(CameraInterface):
    """Orbbec RGB-D camera backend using ``pyorbbecsdk``."""

    camera_type = "orbbec-gemini305"

    def __init__(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        warmup_frames: int = 15,
        serial_number: str | None = None,
        color_format: str = "RGB",
        enable_depth: bool = False,
        require_depth: bool = False,
        align_depth_to_color: bool = True,
        max_frame_wait_attempts: int = 30,
        startup_attempts: int = 2,
        startup_retry_delay: float = 1.0,
        startup_timeout_s: float = 5.0,
    ) -> None:
        self.width = int(width or 0)
        self.height = int(height or 0)
        self.fps = int(fps or 0)
        self.warmup_frames = int(warmup_frames)
        self.serial_number = serial_number
        self.color_format = color_format
        self.enable_depth = bool(enable_depth or require_depth)
        self.require_depth = bool(require_depth)
        self.align_depth_to_color = bool(align_depth_to_color)
        self.max_frame_wait_attempts = max(1, int(max_frame_wait_attempts))
        self.startup_attempts = int(startup_attempts)
        self.startup_retry_delay = float(startup_retry_delay)
        self.startup_timeout_s = float(startup_timeout_s)
        if self.startup_attempts < 1 or not math.isfinite(self.startup_timeout_s) or self.startup_timeout_s <= 0:
            raise ValueError("Orbbec startup attempts and timeout must be positive.")
        if not math.isfinite(self.startup_retry_delay) or self.startup_retry_delay < 0:
            raise ValueError("Orbbec startup retry delay must be nonnegative.")

        self._ob: Any | None = None
        self._context: Any | None = None
        self._cv2: Any | None = None
        self.pipeline: Any | None = None
        self.config: Any | None = None
        self.color_profile: Any | None = None
        self.depth_profile: Any | None = None
        self.align_filter: Any | None = None
        self._intrinsics: CameraIntrinsics | None = None

    @property
    def is_connected(self) -> bool:
        return self.pipeline is not None

    def connect(self) -> Any:
        if self.is_connected:
            return self.pipeline
        errors = []
        for attempt in range(1, self.startup_attempts + 1):
            try:
                self._open()
                first = self._capture_frame(timeout_s=self.startup_timeout_s)
                first.require_color()
                if self.depth_profile is not None:
                    first.require_depth()
                del first
                self.warmup(self.warmup_frames)
                if attempt > 1:
                    print(f"Orbbec {self.serial_number or ''}: recovered on startup attempt {attempt}")
                return self.pipeline
            except Exception as exc:
                errors.append(str(exc))
            except BaseException:
                self.disconnect()
                raise
            # Leave the exception scope before GC so traceback locals release SDK handles.
            self.disconnect()
            gc.collect()
            if attempt < self.startup_attempts:
                print(f"Orbbec {self.serial_number or ''}: startup attempt {attempt}/{self.startup_attempts} "
                      f"failed ({errors[-1]}); released device, retrying", file=sys.stderr)
                time.sleep(self.startup_retry_delay)
        raise RuntimeError(f"Orbbec startup failed after {self.startup_attempts} attempts: {'; '.join(errors)}")

    def _open(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "opencv-python is required for OrbbecGeminiCamera color conversion."
            ) from exc

        ob = _import_orbbec_sdk()
        ctx = ob.Context()
        self._context = ctx
        device_list = ctx.query_devices()
        if device_list.get_count() == 0:
            raise RuntimeError("No Orbbec camera found.")

        if self.serial_number:
            device = device_list.get_device_by_serial_number(self.serial_number)
        else:
            device = device_list.get_device_by_index(0)

        self._ob = ob
        self._cv2 = cv2
        self.pipeline = ob.Pipeline(device)
        self.config = ob.Config()

        color_profiles = self.pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        self.color_profile = _select_orbbec_color_profile(
            color_profiles,
            ob,
            self.width,
            self.height,
            self.fps,
            self.color_format,
        )
        self.config.enable_stream(self.color_profile)
        self._intrinsics = _orbbec_intrinsics_to_camera_intrinsics(
            self.color_profile.get_intrinsic(),
            self.color_profile.get_distortion(),
        )

        depth_enabled = False
        if self.enable_depth:
            try:
                depth_profiles = self.pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                self.depth_profile = depth_profiles.get_default_video_stream_profile()
                self.config.enable_stream(self.depth_profile)
                depth_enabled = True
            except Exception as exc:
                if self.require_depth:
                    raise RuntimeError("Failed to enable Orbbec depth stream.") from exc

        mode = (
            ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE
            if depth_enabled
            else ob.OBFrameAggregateOutputMode.COLOR_FRAME_REQUIRE
        )
        self.config.set_frame_aggregate_output_mode(mode)
        if depth_enabled and self.align_depth_to_color:
            self.align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)

        if depth_enabled:
            self.pipeline.enable_frame_sync()
        self.pipeline.start(self.config)

    def disconnect(self) -> None:
        try:
            if self.pipeline is not None:
                self.pipeline.stop()
        except Exception as exc:
            print(f"Warning: Orbbec stop failed: {exc}", file=sys.stderr)
        finally:
            self.pipeline = None
            self.config = None
            self.color_profile = None
            self.depth_profile = None
            self.align_filter = None
            self._intrinsics = None
            self._context = None

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return self._intrinsics

    def _capture_frame(self, timeout_s: float | None = None) -> CameraFrame:
        if self.pipeline is None or self._ob is None or self._cv2 is None:
            raise RuntimeError("Orbbec camera is not connected. Call connect() first.")

        frames = None
        color_frame = None
        depth_frame = None
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        for _ in range(self.max_frame_wait_attempts):
            wait_ms = 1000
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                wait_ms = max(1, min(1000, int(remaining * 1000)))
            frames = self.pipeline.wait_for_frames(wait_ms)
            if not frames:
                continue
            if self.align_filter is not None:
                aligned = self.align_filter.process(frames)
                if aligned is None:
                    continue
                frames = aligned.as_frame_set() if hasattr(aligned, "as_frame_set") else aligned
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame() if self.enable_depth else None
            if color_frame and (not self.require_depth or depth_frame):
                break

        if not frames:
            raise RuntimeError("Timed out waiting for Orbbec frames.")
        if not color_frame:
            raise RuntimeError("Failed to capture an Orbbec color frame.")
        if self.require_depth and not depth_frame:
            raise RuntimeError("Failed to capture an Orbbec depth frame.")

        depth_image = None
        depth_scale = None
        if depth_frame:
            depth_image = _orbbec_depth_frame_to_uint16(depth_frame)
            depth_scale = float(depth_frame.get_depth_scale()) / 1000.0

        return CameraFrame(
            color=_orbbec_color_frame_to_bgr(color_frame, self._ob, self._cv2),
            depth=depth_image,
            intrinsics=self._intrinsics,
            depth_scale=depth_scale,
            timestamp_s=float(color_frame.get_timestamp()) / 1000.0,
            color_format="bgr8",
            camera_type=self.camera_type,
            metadata={
                "color_format": str(color_frame.get_format()),
                "aligned_depth_to_color": bool(self.align_filter is not None),
            },
        )


class OpenCVCamera(CameraInterface):
    """Generic RGB camera backend using ``cv2.VideoCapture``."""

    camera_type = "opencv"

    def __init__(
        self,
        device_index: int | str = 0,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        warmup_frames: int = 5,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.warmup_frames = int(warmup_frames)
        self.capture: Any | None = None
        self._cv2: Any | None = None

    @property
    def is_connected(self) -> bool:
        return self.capture is not None and bool(self.capture.isOpened())

    def connect(self) -> Any:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "opencv-python is required for OpenCVCamera. "
                "Install it with `pip install opencv-python`."
            ) from exc

        self._cv2 = cv2
        self.capture = cv2.VideoCapture(self.device_index)
        if not self.capture.isOpened():
            self.capture = None
            raise RuntimeError(f"Failed to open camera device: {self.device_index!r}")

        if self.width is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
        if self.fps is not None:
            self.capture.set(cv2.CAP_PROP_FPS, int(self.fps))

        self.warmup(self.warmup_frames)
        return self.capture

    def disconnect(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.capture = None

    def _capture_frame(self) -> CameraFrame:
        if self.capture is None:
            raise RuntimeError("OpenCV camera is not connected. Call connect() first.")

        ok, color_image = self.capture.read()
        if not ok or color_image is None:
            raise RuntimeError("Failed to capture frame from OpenCV camera.")

        return CameraFrame(
            color=color_image.copy(),
            depth=None,
            intrinsics=None,
            depth_scale=None,
            timestamp_s=time.time(),
            color_format="bgr8",
            camera_type=self.camera_type,
        )


CameraT = TypeVar("CameraT", bound=CameraInterface)


def create_camera(camera_type: str = DEFAULT_CAMERA_TYPE, **kwargs: Any) -> CameraInterface:
    """Create a camera backend by name.

    Examples:
        ``create_camera()`` returns a RealSense D435i backend.
        ``create_camera("webcam", device_index=0)`` returns an OpenCV backend.
    """

    key = _normalize_camera_type(camera_type)
    try:
        camera_cls = _CAMERA_REGISTRY[key]
    except KeyError as exc:
        supported = ", ".join(sorted(_CAMERA_REGISTRY))
        raise ValueError(
            f"Unsupported camera type: {camera_type!r}. Supported aliases: {supported}"
        ) from exc
    return camera_cls(**kwargs)


def register_camera(
    camera_type: str,
    camera_cls: type[CameraT],
    *aliases: str,
) -> None:
    """Register a custom camera implementation for ``create_camera``."""

    if not issubclass(camera_cls, CameraInterface):
        raise TypeError("camera_cls must inherit from CameraInterface")

    for name in (camera_type, *aliases):
        _CAMERA_REGISTRY[_normalize_camera_type(name)] = camera_cls


def _normalize_camera_type(camera_type: str) -> str:
    return camera_type.strip().lower().replace("_", "-")


def _write_image(path: str | Path, image: np.ndarray) -> str:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python is required for saving camera images. "
            "Install it with `pip install opencv-python`."
        ) from exc

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), image)
    if not ok:
        raise OSError(f"Failed to write image: {output_path}")
    return str(output_path)


def _realsense_intrinsics_to_camera_intrinsics(intrinsics: Any) -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=float(intrinsics.fx),
        fy=float(intrinsics.fy),
        cx=float(intrinsics.ppx),
        cy=float(intrinsics.ppy),
        width=int(intrinsics.width),
        height=int(intrinsics.height),
        coeffs=tuple(float(value) for value in getattr(intrinsics, "coeffs", ())),
    )


def _import_orbbec_sdk() -> Any:
    try:
        import pyorbbecsdk as ob

        return ob
    except ImportError:
        vendored = Path(__file__).resolve().parent / "third_party"
        if vendored.is_dir():
            sys.path = [p for p in sys.path if p != str(vendored)]
            sys.path.insert(0, str(vendored))
        sys.modules.pop("pyorbbecsdk", None)

        try:
            import pyorbbecsdk as ob

            return ob
        except ImportError as second_exc:
            raise ImportError(
                "pyorbbecsdk is required for OrbbecGeminiCamera. "
                "This checkout includes a Linux CPython 3.10 vendored build; "
                "run Orbbec capture with Python 3.10 or install a matching "
                "pyorbbecsdk build for the active Python."
            ) from second_exc


def _select_orbbec_color_profile(
    profiles: Any,
    ob: Any,
    width: int,
    height: int,
    fps: int,
    color_format: str,
) -> Any:
    fmt = getattr(ob.OBFormat, color_format.upper(), ob.OBFormat.UNKNOWN_FORMAT)
    try:
        return profiles.get_video_stream_profile(width, height, fmt, fps)
    except Exception:
        if width or height or fps:
            raise
        return profiles.get_default_video_stream_profile()


def _orbbec_intrinsics_to_camera_intrinsics(
    intrinsics: Any,
    distortion: Any | None = None,
) -> CameraIntrinsics:
    coeffs: tuple[float, ...] = ()
    if distortion is not None:
        coeffs5 = (
            float(distortion.k1),
            float(distortion.k2),
            float(distortion.p1),
            float(distortion.p2),
            float(distortion.k3),
        )
        coeffs8 = coeffs5 + (
            float(getattr(distortion, "k4", 0.0)),
            float(getattr(distortion, "k5", 0.0)),
            float(getattr(distortion, "k6", 0.0)),
        )
        coeffs = coeffs8 if any(abs(value) > 0.0 for value in coeffs8[5:]) else coeffs5

    return CameraIntrinsics(
        fx=float(intrinsics.fx),
        fy=float(intrinsics.fy),
        cx=float(intrinsics.cx),
        cy=float(intrinsics.cy),
        width=int(intrinsics.width),
        height=int(intrinsics.height),
        coeffs=coeffs,
    )


def _orbbec_color_frame_to_bgr(frame: Any, ob: Any, cv2: Any) -> np.ndarray:
    width = int(frame.get_width())
    height = int(frame.get_height())
    color_format = frame.get_format()
    data = np.asanyarray(frame.get_data())

    if color_format == ob.OBFormat.RGB:
        return cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    if color_format == ob.OBFormat.BGR:
        return data.reshape(height, width, 3).copy()
    if color_format == ob.OBFormat.RGBA:
        return cv2.cvtColor(data.reshape(height, width, 4), cv2.COLOR_RGBA2BGR)
    if color_format == ob.OBFormat.BGRA:
        return cv2.cvtColor(data.reshape(height, width, 4), cv2.COLOR_BGRA2BGR)
    if color_format in (ob.OBFormat.YUYV, ob.OBFormat.YUY2):
        return cv2.cvtColor(data.reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
    if color_format == ob.OBFormat.UYVY:
        return cv2.cvtColor(data.reshape(height, width, 2), cv2.COLOR_YUV2BGR_UYVY)
    if color_format == ob.OBFormat.NV12:
        return cv2.cvtColor(data.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)
    if color_format == ob.OBFormat.NV21:
        return cv2.cvtColor(data.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV21)
    if color_format == ob.OBFormat.I420:
        return cv2.cvtColor(data.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_I420)
    if color_format == ob.OBFormat.MJPG:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is not None:
            return image

    raise RuntimeError(f"Unsupported Orbbec color format: {color_format}")


def _orbbec_depth_frame_to_uint16(frame: Any) -> np.ndarray:
    return np.frombuffer(frame.get_data(), dtype=np.uint16).reshape(
        int(frame.get_height()),
        int(frame.get_width()),
    ).copy()


_CAMERA_REGISTRY: dict[str, type[CameraInterface]] = {
    "realsense": RealSenseD435iCamera,
    "realsense-d435i": RealSenseD435iCamera,
    "d435i": RealSenseD435iCamera,
    "rs-d435i": RealSenseD435iCamera,
    "orbbec": OrbbecGeminiCamera,
    "orbbec-gemini": OrbbecGeminiCamera,
    "orbbec-gemini305": OrbbecGeminiCamera,
    "gemini305": OrbbecGeminiCamera,
    "gemini-305": OrbbecGeminiCamera,
    "opencv": OpenCVCamera,
    "webcam": OpenCVCamera,
    "usb": OpenCVCamera,
    "usb-camera": OpenCVCamera,
}


AbstractCamera = CameraInterface
DefaultCamera = RealSenseD435iCamera
OrbbecCamera = OrbbecGeminiCamera
RealSenseCamera = RealSenseD435iCamera


__all__ = [
    "AbstractCamera",
    "CameraFrame",
    "CameraInterface",
    "CameraIntrinsics",
    "DefaultCamera",
    "OpenCVCamera",
    "OrbbecCamera",
    "OrbbecGeminiCamera",
    "RealSenseCamera",
    "RealSenseD435iCamera",
    "create_camera",
    "register_camera",
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Capture one RGB-D frame pair.")
    parser.add_argument("--camera-type", default=DEFAULT_CAMERA_TYPE)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--serial", default=None, help="Optional camera serial number.")
    parser.add_argument("--output-dir", default="captures")
    args = parser.parse_args()

    with create_camera(
        args.camera_type,
        width=args.width,
        height=args.height,
        fps=args.fps,
        serial_number=args.serial,
    ) as cam:
        color_path, depth_path = cam.save_rgbd_timestamped(args.output_dir)
        print(f"saved color -> {color_path}")
        print(f"saved depth -> {depth_path}")
