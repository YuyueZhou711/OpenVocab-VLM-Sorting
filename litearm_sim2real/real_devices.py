"""Real-hardware REAF devices for RealSense (D405 / D435i) and LiteArm SE + LiteGrip."""

from __future__ import annotations

import datetime
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Mapping

from dm_env import specs
from etils import epath
from gdm_robotics.interfaces import types as gdmr_types
import numpy as np
from reaf.common import device_sequence_coordinator
from reaf.common import time_trigger
from reaf.core import device as reaf_device
from reaf.core import device_layer as dl_module
from typing_extensions import override

from litearm_sim2real.config_cal import CameraStreamConfig, load_camera_config
from litearm_sim2real.constants import (
    ARM_FOLLOW_KD,
    ARM_FOLLOW_KP,
    ARM_JOINTS,
    ARM_PORT_DEFAULT,
    CAM_FPS,
    CAM_H,
    CAM_VISUAL_PRESET_DEFAULT,
    CAM_W,
    CAN_BITRATE,
    CAN_CHANNEL,
    CONTROL_PERIOD_S,
    FOLLOWER,
    FOLLOWER_COMMAND_TIMESTAMP,
    GOAL_POSITION_KEYS,
    GRIPPER_JOINT,
    GRIPPER_WORK_STROKE_MM,
    JOINT_BOUNDS,
    JOINT_POSITION_KEYS,
    JOINTS,
    LITEGRIP_PAYLOAD_COM_M,
    LITEGRIP_PAYLOAD_MASS_KG,
    OVERHEAD_CAM,
    OVERHEAD_CAM_DEPTH,
    REALSENSE_SERIAL_DEFAULT,
    ROBOT,
)
from litearm_sim2real.safety import LiteArmSafetyAndIk


def check_can_up(channel: str = CAN_CHANNEL) -> None:
    """Checks SocketCAN interface state, raising actionable fix if DOWN."""
    state = epath.Path(f"/sys/class/net/{channel}/operstate")
    if not state.exists():
        raise RuntimeError(
            f"No CAN interface '{channel}'. Is the USB-CAN adapter plugged in?"
        )
    if state.read_text().strip().lower() == "down":
        raise RuntimeError(
            f"CAN interface '{channel}' is DOWN. Bring it up first with:\n"
            f"  sudo ip link set {channel} type can bitrate {CAN_BITRATE} && "
            f"sudo ip link set {channel} up"
        )


def probe_hardware_readonly(
    *,
    arm_port: str | None = ARM_PORT_DEFAULT,
    can_channel: str = CAN_CHANNEL,
    realsense_serial: str | None = REALSENSE_SERIAL_DEFAULT,
) -> dict[str, Any]:
    """Non-actuating probe of RealSense (D405/D435i), LiteArm SE USB CDC, and LiteGrip CAN."""
    import pyrealsense2 as rs

    report: dict[str, Any] = {}

    # 1. RealSense probe
    try:
        ctx = rs.context()
        devs = list(ctx.query_devices())
        cam_list = [
            {
                "name": d.get_info(rs.camera_info.name),
                "serial": d.get_info(rs.camera_info.serial_number),
                "firmware": d.get_info(rs.camera_info.firmware_version),
                "usb_type": d.get_info(rs.camera_info.usb_type_descriptor),
            }
            for d in devs
        ]
        report["realsense_devices"] = cam_list
        if realsense_serial and not any(c["serial"] == realsense_serial for c in cam_list):
            report["realsense_warning"] = f"Requested serial {realsense_serial} not in {cam_list}"
    except Exception as exc:  # noqa: BLE001
        report["realsense_devices"] = []
        report["realsense_error"] = str(exc)

    # 2. LiteArm USB CDC read-only state probe
    try:
        import litearm as pa

        with pa.Arm(port=arm_port).connect() as arm:
            st = arm.get_state(refresh=True, timeout=0.6).value
            fl = arm.get_tcp(timeout=0.6).value
            report["litearm"] = {
                "connected": True,
                "firmware": arm.firmware,
                "n_joints": arm.n,
                "enabled": bool(st.enabled) if st else None,
                "faulted": bool(st.faulted) if st else None,
                "flags": list(st.flag_names) if st else [],
                "q_rad": [round(float(x), 6) for x in st.q] if st else None,
                "flange_tcp": [round(float(x), 6) for x in fl] if fl else None,
            }
    except Exception as exc:  # noqa: BLE001
        report["litearm"] = {
            "connected": False,
            "reason": str(exc),
        }

    # 3. SocketCAN + LiteGrip probe (read-only if interface is UP)
    can_state_path = epath.Path(f"/sys/class/net/{can_channel}/operstate")
    operstate = can_state_path.read_text().strip() if can_state_path.exists() else "missing"
    report["can"] = {"channel": can_channel, "operstate": operstate}
    if operstate.lower() != "down" and operstate != "missing":
        try:
            from litegrip import LiteGrip

            with LiteGrip(can_channel, disable_on_disconnect=False) as grp:
                grp.load_calibration()
                grp.refresh_status()
                gst = grp.get_state(wait=True)
                report["litegrip"] = {
                    "connected": grp.is_connected,
                    "position_mm": round(float(gst.position_mm), 3),
                    "force_n": round(float(gst.force_n), 3),
                    "error_code": int(gst.error_code),
                    "stale": bool(gst.is_stale()),
                }
        except Exception as exc:  # noqa: BLE001
            report["litegrip"] = {"connected": False, "reason": str(exc)}
    else:
        report["litegrip"] = {
            "connected": False,
            "reason": f"{can_channel} is {operstate}; run: sudo ip link set {can_channel} type can bitrate {CAN_BITRATE} && sudo ip link set {can_channel} up",
        }
    return report


def _resolve_visual_preset_id(sensor: Any, preset: str | int | None) -> float | None:
    """Resolves a RealSense visual preset name (e.g. 'Default', 'High Accuracy') or integer."""
    import pyrealsense2 as rs

    if preset is None or not sensor.supports(rs.option.visual_preset):
        return None
    if isinstance(preset, (int, float)):
        return float(preset)
    target = str(preset).strip().lower()
    if not target:
        return None
    rng = sensor.get_option_range(rs.option.visual_preset)
    for idx in range(int(rng.min), int(rng.max) + 1):
        try:
            desc = str(sensor.get_option_value_description(rs.option.visual_preset, idx))
        except Exception:  # noqa: BLE001
            continue
        if desc.strip().lower() == target:
            return float(idx)
    raise ValueError(f"Unknown RealSense visual preset {preset!r}")


class RealSenseCameraDevice(reaf_device.Device):
    """REAF device streaming aligned RGB and metric Depth from RealSense (D405 / D435i)."""

    def __init__(
        self,
        *,
        name: str = OVERHEAD_CAM,
        serial: str | None = REALSENSE_SERIAL_DEFAULT,
        width: int = CAM_W,
        height: int = CAM_H,
        fps: int = CAM_FPS,
        visual_preset: str | int | None = CAM_VISUAL_PRESET_DEFAULT,
        enable_depth_filters: bool = True,
        config_dir: str | Path | None = None,
    ) -> None:
        if config_dir is not None:
            cam_cfg = load_camera_config(config_dir)
            serial = cam_cfg.camera_serial or serial
            width = cam_cfg.image_width
            height = cam_cfg.image_height
            fps = cam_cfg.fps
            visual_preset = cam_cfg.visual_preset
            enable_depth_filters = cam_cfg.enable_depth_filters

        self._name = name
        self._serial = serial
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._visual_preset = visual_preset
        self._enable_depth_filters = bool(enable_depth_filters)
        self._rgb_key = name
        self._depth_key = f"{name}_depth"

        self._pipe = None
        self._depth_scale = 0.0001
        self._camera_name = ""
        self._camera_serial = ""
        self._firmware_version = ""
        self._usb_type = ""
        self._stereo_baseline_mm: float | None = None
        self._intrinsics: tuple[float, float, float, float] | None = None
        self._k_matrix: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        self._distortion_model: str = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_rgb: np.ndarray | None = None
        self._latest_depth: np.ndarray | None = None
        self._latest_depth_raw: np.ndarray | None = None
        self._last_error: BaseException | None = None

    def _build_depth_filters(self) -> list[Any]:
        import pyrealsense2 as rs

        if not self._enable_depth_filters:
            return []
        spatial = rs.spatial_filter()
        spatial.set_option(rs.option.filter_magnitude, 2)
        spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
        spatial.set_option(rs.option.filter_smooth_delta, 20)
        temporal = rs.temporal_filter()
        temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
        temporal.set_option(rs.option.filter_smooth_delta, 20)
        return [spatial, temporal]

    def connect(self, timeout_s: float = 6.0) -> None:
        if self._pipe is not None:
            return
        import pyrealsense2 as rs

        ctx = rs.context()
        devs = list(ctx.query_devices())
        if not devs:
            raise RuntimeError("No Intel RealSense camera detected on USB.")
        serial_map = {d.get_info(rs.camera_info.serial_number): d for d in devs}
        if self._serial:
            if self._serial not in serial_map:
                found = [
                    f"{d.get_info(rs.camera_info.name)} ({d.get_info(rs.camera_info.serial_number)})"
                    for d in devs
                ]
                raise RuntimeError(
                    f"Requested RealSense serial {self._serial!r} not found. Connected: {found}"
                )
            target_serial = self._serial
        else:
            target_serial = devs[0].get_info(rs.camera_info.serial_number)

        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(target_serial)
        cfg.enable_stream(rs.stream.color, self._width, self._height, rs.format.rgb8, self._fps)
        cfg.enable_stream(rs.stream.depth, self._width, self._height, rs.format.z16, self._fps)

        prof = pipe.start(cfg)
        self._pipe = pipe
        dev = prof.get_device()
        depth_sensor = dev.first_depth_sensor()

        preset_id = _resolve_visual_preset_id(depth_sensor, self._visual_preset)
        if preset_id is not None:
            depth_sensor.set_option(rs.option.visual_preset, preset_id)

        self._camera_name = str(dev.get_info(rs.camera_info.name))
        self._camera_serial = str(dev.get_info(rs.camera_info.serial_number))
        self._firmware_version = str(dev.get_info(rs.camera_info.firmware_version))
        self._usb_type = str(dev.get_info(rs.camera_info.usb_type_descriptor))
        self._depth_scale = float(depth_sensor.get_depth_scale())
        if depth_sensor.supports(rs.option.stereo_baseline):
            self._stereo_baseline_mm = float(depth_sensor.get_option(rs.option.stereo_baseline))

        c_prof = prof.get_stream(rs.stream.color).as_video_stream_profile()
        intr = c_prof.get_intrinsics()
        self._intrinsics = (float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy))
        self._k_matrix = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._dist_coeffs = np.asarray(list(intr.coeffs), dtype=np.float64)
        self._distortion_model = str(intr.model).split(".")[-1]

        align = rs.align(rs.stream.color)
        filters = self._build_depth_filters()

        # Warm up auto-exposure and temporal filter synchronously
        deadline = time.monotonic() + timeout_s
        for _ in range(12):
            wait_ms = max(1000, int((deadline - time.monotonic()) * 1000))
            fs = align.process(pipe.wait_for_frames(wait_ms))
            c_frm = fs.get_color_frame()
            d_frm = fs.get_depth_frame()
            if c_frm and d_frm:
                d_raw = (
                    np.asanyarray(d_frm.get_data()).astype(np.float32) * np.float32(self._depth_scale)
                )
                d_proc = d_frm
                for flt in filters:
                    d_proc = flt.process(d_proc)
                d_filt = (
                    np.asanyarray(d_proc.get_data()).astype(np.float32) * np.float32(self._depth_scale)
                )
                self._latest_rgb = np.array(np.asanyarray(c_frm.get_data()), dtype=np.uint8, copy=True)
                self._latest_depth_raw = d_raw
                self._latest_depth = d_filt

        if self._latest_rgb is None or self._latest_depth is None:
            pipe.stop()
            self._pipe = None
            raise RuntimeError(f"{self._camera_name or 'RealSense'} produced no aligned frames during warmup")

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(pipe, align, filters),
            name="realsense-reader",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self, pipe: Any, align: Any, filters: list[Any]) -> None:
        while not self._stop.is_set():
            try:
                fs = align.process(pipe.wait_for_frames(2000))
                c_frm = fs.get_color_frame()
                d_frm = fs.get_depth_frame()
                if not c_frm or not d_frm:
                    continue
                rgb = np.array(np.asanyarray(c_frm.get_data()), dtype=np.uint8, copy=True)
                dep_raw = (
                    np.asanyarray(d_frm.get_data()).astype(np.float32) * np.float32(self._depth_scale)
                )
                d_proc = d_frm
                for flt in filters:
                    d_proc = flt.process(d_proc)
                dep = (
                    np.asanyarray(d_proc.get_data()).astype(np.float32) * np.float32(self._depth_scale)
                )
                with self._lock:
                    self._latest_rgb = rgb
                    self._latest_depth_raw = dep_raw
                    self._latest_depth = dep
                # Brief yield so Python's main control/IK thread never starves on the GIL
                time.sleep(0.002)
            except Exception as exc:  # noqa: BLE001
                self._last_error = exc
                time.sleep(0.02)

    @property
    def intrinsics_fx_fy_cx_cy(self) -> tuple[float, float, float, float] | None:
        return self._intrinsics

    @property
    def k_matrix(self) -> np.ndarray | None:
        return None if self._k_matrix is None else self._k_matrix.copy()

    @property
    def dist_coeffs(self) -> np.ndarray | None:
        return None if self._dist_coeffs is None else self._dist_coeffs.copy()

    @property
    def camera_name(self) -> str:
        return self._camera_name

    @property
    def camera_serial(self) -> str:
        return self._camera_serial

    @property
    def depth_scale(self) -> float:
        return self._depth_scale

    def build_stream_config(self) -> CameraStreamConfig:
        """Builds a persistable `CameraStreamConfig` from the active live connection."""
        if self._k_matrix is None or self._dist_coeffs is None:
            raise RuntimeError("Call connect() before build_stream_config()")
        return CameraStreamConfig(
            camera_model=self._camera_name,
            camera_serial=self._camera_serial,
            firmware_version=self._firmware_version,
            usb_type=self._usb_type,
            image_width=self._width,
            image_height=self._height,
            fps=self._fps,
            depth_scale=self._depth_scale,
            k_mat=self._k_matrix.copy(),
            dist_coeffs=self._dist_coeffs.copy(),
            distortion_model=self._distortion_model,
            stereo_baseline_mm=self._stereo_baseline_mm,
            visual_preset=str(self._visual_preset or "Default"),
            enable_depth_filters=self._enable_depth_filters,
            configured_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    def get_latest_raw_depth(self) -> np.ndarray:
        """Returns the latest unfiltered aligned metric depth map (meters)."""
        with self._lock:
            if self._latest_depth_raw is None:
                raise RuntimeError("RealSense raw depth buffer empty")
            return self._latest_depth_raw.copy()

    def get_latest_rgb_fast(self) -> np.ndarray | None:
        """Returns a copy of only the latest RGB frame (skips float32 depth copy for fast video)."""
        with self._lock:
            if self._latest_rgb is None:
                return None
            return self._latest_rgb.copy()

    @property
    @override
    def name(self) -> str:
        return self._name

    @override
    def measurements_spec(self) -> Dict[str, specs.Array]:
        return {
            self._rgb_key: specs.Array(shape=(self._height, self._width, 3), dtype=np.uint8),
            self._depth_key: specs.Array(shape=(self._height, self._width), dtype=np.float32),
        }

    @override
    def commands_spec(self) -> Dict[str, Any]:
        return {}

    @override
    def get_measurements(self) -> Mapping[str, Any]:
        if self._pipe is None:
            self.connect()
        with self._lock:
            if self._latest_rgb is None or self._latest_depth is None:
                raise RuntimeError(f"{self._camera_name or 'RealSense'} buffer empty (last_error={self._last_error})")
            return {
                self._rgb_key: self._latest_rgb.copy(),
                self._depth_key: self._latest_depth.copy(),
            }

    @override
    def set_commands(self, commands: Mapping[str, gdmr_types.ArrayType]) -> None:
        del commands

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pipe is not None:
            try:
                self._pipe.stop()
            finally:
                self._pipe = None


# Backwards-compatible alias for older imports
RealSenseD435Device = RealSenseCameraDevice


class RemoteThorCameraDevice(reaf_device.Device):
    """REAF Device streaming aligned RGB + metric Depth from Jetson Thor's D405 HTTP service."""

    def __init__(
        self,
        server_url: str,
        *,
        name: str = OVERHEAD_CAM,
        timeout_s: float = 15.0,
    ) -> None:
        from conveyor_sorting.perception.sam3_client import SAM3RemoteClient

        self._name = name
        self._rgb_key = name
        self._depth_key = f"{name}_depth"
        self._server_url = server_url
        self._client = SAM3RemoteClient(server_url, timeout_s=timeout_s)
        self._video_client: Any = None
        self._connected = False
        self._width = CAM_W
        self._height = CAM_H
        self._depth_scale = 0.0001
        self._camera_name = ""
        self._camera_serial = ""
        self._k_matrix: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        self._distortion_model = ""
        self._rgb_lock = threading.Lock()
        self._latest_rgb: np.ndarray | None = None
        self._rgb_stop = threading.Event()
        self._rgb_thread: threading.Thread | None = None

    def connect(self) -> None:
        if self._connected:
            return
        info = self._client.camera_info()
        if not info.get("connected"):
            raise RuntimeError(f"Thor remote camera not connected: {info}")
        self._width = int(info.get("image_width", CAM_W))
        self._height = int(info.get("image_height", CAM_H))
        self._depth_scale = float(info.get("depth_scale", 0.0001))
        self._camera_name = str(info.get("camera_model", "RealSense D405 (Thor)"))
        self._camera_serial = str(info.get("camera_serial", ""))
        self._k_matrix = np.asarray(info["K"], dtype=np.float64).reshape(3, 3)
        self._dist_coeffs = np.asarray(info.get("dist_coeffs", [0.0] * 5), dtype=np.float64)
        self._distortion_model = str(info.get("distortion_model", "inverse_brown_conrady"))
        self._connected = True

    def start_video_stream(self) -> None:
        """Starts lightweight 10 Hz background JPEG polling on a dedicated client during motion."""
        if self._rgb_thread is not None:
            return
        from conveyor_sorting.perception.sam3_client import SAM3RemoteClient

        self._video_client = SAM3RemoteClient(self._server_url, timeout_s=2.5)
        self._rgb_stop.clear()
        self._rgb_thread = threading.Thread(
            target=self._rgb_poll_loop, name="thor-rgb-video-10hz", daemon=True
        )
        self._rgb_thread.start()

    def stop_video_stream(self) -> None:
        self._rgb_stop.set()
        if self._rgb_thread is not None:
            self._rgb_thread.join(timeout=1.5)
            self._rgb_thread = None
        if self._video_client is not None:
            self._video_client.close()
            self._video_client = None

    def _rgb_poll_loop(self) -> None:
        while not self._rgb_stop.is_set():
            t0 = time.monotonic()
            try:
                if self._video_client is not None:
                    rgb = self._video_client.camera_rgb_fast(jpeg_quality=80)
                    with self._rgb_lock:
                        self._latest_rgb = rgb
            except Exception:  # noqa: BLE001
                pass
            dt = time.monotonic() - t0
            self._rgb_stop.wait(max(0.01, 0.10 - dt))

    @property
    def k_matrix(self) -> np.ndarray | None:
        return None if self._k_matrix is None else self._k_matrix.copy()

    @property
    def dist_coeffs(self) -> np.ndarray | None:
        return None if self._dist_coeffs is None else self._dist_coeffs.copy()

    @property
    def camera_name(self) -> str:
        return self._camera_name

    @property
    def camera_serial(self) -> str:
        return self._camera_serial

    @property
    def depth_scale(self) -> float:
        return self._depth_scale

    def get_latest_rgb_fast(self) -> np.ndarray | None:
        with self._rgb_lock:
            if self._latest_rgb is not None:
                return self._latest_rgb.copy()
        return None

    @property
    @override
    def name(self) -> str:
        return self._name

    @override
    def measurements_spec(self) -> Dict[str, specs.Array]:
        return {
            self._rgb_key: specs.Array(shape=(self._height, self._width, 3), dtype=np.uint8),
            self._depth_key: specs.Array(shape=(self._height, self._width), dtype=np.float32),
        }

    @override
    def commands_spec(self) -> Dict[str, Any]:
        return {}

    @override
    def get_measurements(self) -> Mapping[str, Any]:
        if not self._connected:
            self.connect()
        rgb, dep = self._client.camera_frame(include_depth=True, jpeg_quality=92)
        if dep is None:
            raise RuntimeError("Thor remote camera returned empty depth frame")
        with self._rgb_lock:
            self._latest_rgb = rgb
        return {self._rgb_key: rgb, self._depth_key: dep}

    @override
    def set_commands(self, commands: Mapping[str, gdmr_types.ArrayType]) -> None:
        del commands

    def close(self) -> None:
        self.stop_video_stream()
        self._connected = False
        self._client.close()


class LiteArmRealFollowerDevice(reaf_device.Device):
    """REAF Device wrapping real LiteArm SE (50 Hz joint_follow) + LiteGrip (200 Hz MIT)."""

    def __init__(
        self,
        *,
        safety: LiteArmSafetyAndIk,
        arm_port: str | None = ARM_PORT_DEFAULT,
        can_channel: str = CAN_CHANNEL,
        arm_kp: tuple[float, ...] = ARM_FOLLOW_KP,
        arm_kd: tuple[float, ...] = ARM_FOLLOW_KD,
        grip_kp: float = 50.0,
        grip_kd: float = 1.5,
        grip_max_vel_mm_s: float = 50.0,
        grip_max_lead_mm: float = 1.5,
        max_step_rad: float = 0.12,
        enable_motion: bool = True,
        payload_mass_kg: float = LITEGRIP_PAYLOAD_MASS_KG,
        payload_com_m: tuple[float, float, float] = LITEGRIP_PAYLOAD_COM_M,
    ) -> None:
        self._safety = safety
        self._arm_port = arm_port
        self._can_channel = can_channel
        self._arm_kp = tuple(float(x) for x in arm_kp)
        self._arm_kd = tuple(float(x) for x in arm_kd)
        self._grip_kp = float(grip_kp)
        self._grip_kd = float(grip_kd)
        self._grip_max_vel_mm_s = float(grip_max_vel_mm_s)
        self._grip_max_lead_mm = float(grip_max_lead_mm)
        self._max_step_rad = float(max_step_rad)
        self._enable_motion = bool(enable_motion)
        self._payload_mass_kg = max(0.0, float(payload_mass_kg))
        self._payload_com_m = tuple(float(x) for x in payload_com_m)

        self._arm = None
        self._gripper = None
        self._last_cmd_timestamp_ns: int = 0
        self._arm_target_q = np.zeros(7, dtype=np.float64)
        self._grip_target_mm = GRIPPER_WORK_STROKE_MM
        self._grip_cmd_mm = GRIPPER_WORK_STROKE_MM
        self._grip_closed_rad = 0.0
        self._grip_opened_rad = 0.0
        self._grip_close_sign = 1.0
        self._grip_rad_to_mm = 73.4573
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._arm_thread: threading.Thread | None = None
        self._grip_thread: threading.Thread | None = None
        self._fault_error: BaseException | None = None

    def connect(self) -> None:
        if self._arm is not None:
            return
        import litearm as pa
        from litegrip import LiteGrip

        check_can_up(self._can_channel)
        arm = pa.Arm(port=self._arm_port).connect()
        try:
            st = arm.get_status_now(timeout=0.6).value
            if st.n != 7:
                raise RuntimeError(f"Expected 7 LiteArm joints, got {st.n}")
            if st.joint_fault:
                raise RuntimeError(f"LiteArm joint_fault latched: 0x{st.joint_fault:x}")
        except Exception:
            arm.close()
            raise

        gripper = LiteGrip(channel=self._can_channel, disable_on_disconnect=False)
        try:
            if not gripper.connect():
                raise RuntimeError(f"Failed to connect LiteGrip on {self._can_channel}")
            gripper.load_calibration()
            gripper.refresh_status()
            gst = gripper.get_state(wait=True)
            if gst.is_stale():
                raise RuntimeError("LiteGrip status frame is stale after connect")
            if gst.is_error:
                raise RuntimeError(f"LiteGrip motor error code: {gst.error_code}")
        except Exception:
            gripper.disconnect()
            arm.close()
            raise

        self._arm = arm
        self._gripper = gripper
        cfg = gripper.config
        self._grip_closed_rad = float(cfg.pos_closed_rad)
        self._grip_close_sign = float(cfg.close_sign)
        self._grip_rad_to_mm = float(cfg.rad_to_mm)
        cur_mm = float(np.clip(gst.position_mm, 0.0, 100.0))
        self._arm_target_q = np.asarray(st.q, dtype=np.float64)
        self._grip_target_mm = float(np.clip(cur_mm, 0.0, GRIPPER_WORK_STROKE_MM))
        self._grip_cmd_mm = cur_mm

        if self._enable_motion:
            # Per NEXTFORM CLAUDE.md ordering: enable gripper worker first,
            # then enable arm and immediately send first joint_follow frame.
            res = gripper.enable()
            if not res.ok:
                self.close()
                raise RuntimeError(f"LiteGrip enable failed: {res.message}")
            self._stop.clear()
            self._grip_thread = threading.Thread(
                target=self._gripper_loop, name="litegrip-200hz", daemon=True
            )
            self._grip_thread.start()

            if not arm.get_status_now(timeout=0.5).value.enabled:
                arm.reset()
                arm.enable()
                deadline = time.monotonic() + 0.6
                while time.monotonic() < deadline:
                    if arm.get_state(refresh=True, timeout=0.1).value.enabled:
                        break
                    time.sleep(0.015)
                if not arm.get_state(refresh=True, timeout=0.2).value.enabled:
                    self.close()
                    raise RuntimeError("LiteArm failed to report enabled after reset()+enable()")

            # Configure LiteGrip payload mass & CoM in firmware gravity feedforward BEFORE
            # starting the 50 Hz joint_follow loop so G(q) compensates the 0.58 kg gripper
            # without thread contention or mid-motion torque jumps.
            if self._payload_mass_kg > 0.0 and hasattr(arm, "set_payload"):
                arm.set_payload(self._payload_mass_kg, self._payload_com_m)

            st_now = arm.get_status_now(timeout=0.5).value
            self._arm_target_q = np.asarray(st_now.q, dtype=np.float64)
            arm.joint_follow(list(self._arm_target_q), [0.0] * 7, self._arm_kp, self._arm_kd)
            self._arm_thread = threading.Thread(
                target=self._arm_loop, name="litearm-50hz", daemon=True
            )
            self._arm_thread.start()

    def _arm_loop(self) -> None:
        period = CONTROL_PERIOD_S
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                with self._lock:
                    q = list(self._arm_target_q)
                self._arm.joint_follow(q, [0.0] * 7, self._arm_kp, self._arm_kd)
            except Exception as exc:  # noqa: BLE001
                self._fault_error = exc
                return
            next_t += period
            self._stop.wait(max(0.0, next_t - time.monotonic()))

    def _gripper_loop(self) -> None:
        period = 0.010  # 100 Hz compliant bounded MIT loop (smooth & low Python GIL load)
        next_t = time.monotonic()
        last_t = next_t
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                dt = max(1e-4, min(now - last_t, 0.025))
                last_t = now
                gst = self._gripper.get_state(wait=False)
                if gst.is_error:
                    raise RuntimeError(f"LiteGrip motor fault {gst.error_code}")
                meas_mm = float(np.clip(gst.position_mm, 0.0, 100.0))
                with self._lock:
                    tgt_mm = self._grip_target_mm
                    cmd_mm = self._grip_cmd_mm
                step = float(
                    np.clip(
                        tgt_mm - cmd_mm,
                        -self._grip_max_vel_mm_s * dt,
                        self._grip_max_vel_mm_s * dt,
                    )
                )
                nxt_mm = cmd_mm + step
                nxt_mm = float(
                    np.clip(
                        nxt_mm,
                        meas_mm - self._grip_max_lead_mm,
                        meas_mm + self._grip_max_lead_mm,
                    )
                )
                nxt_mm = float(np.clip(nxt_mm, 0.0, max(GRIPPER_WORK_STROKE_MM, meas_mm)))
                pos_rad = (
                    self._grip_closed_rad
                    - self._grip_close_sign * nxt_mm / self._grip_rad_to_mm
                )
                ok = self._gripper.send_mit_frame(
                    pos_rad, self._grip_kp, self._grip_kd, dq=0.0, tau=0.0
                )
                if not ok:
                    raise RuntimeError(f"LiteGrip MIT frame send failed: {self._gripper.last_send_error}")
                self._gripper.poll(timeout_s=0.001)
                with self._lock:
                    self._grip_cmd_mm = nxt_mm
            except Exception as exc:  # noqa: BLE001
                self._fault_error = exc
                return
            next_t += period
            self._stop.wait(max(0.0, next_t - time.monotonic()))

    @property
    def current_arm_target_q(self) -> np.ndarray:
        """Latest commanded 7-DoF arm target (rad) for smooth segment chaining."""
        with self._lock:
            return self._arm_target_q.copy()

    @property
    def latest_gripper_telemetry(self) -> dict[str, float]:
        """Latest measured LiteGrip jaw opening (mm) and force (N) for grasp diagnostics."""
        with self._lock:
            tgt = float(self._grip_target_mm)
            cmd = float(self._grip_cmd_mm)
        pos_mm = float("nan")
        force_n = float("nan")
        if self._gripper is not None:
            gst = self._gripper.get_state(wait=False)
            pos_mm = float(gst.position_mm)
            force_n = float(gst.force_n)
        return {
            "position_mm": round(pos_mm, 2),
            "force_n": round(force_n, 2),
            "target_mm": round(tgt, 2),
            "cmd_mm": round(cmd, 2),
        }

    @property
    @override
    def name(self) -> str:
        return FOLLOWER

    @override
    def measurements_spec(self) -> Dict[str, specs.Array]:
        out = {
            key: specs.Array(shape=(), dtype=np.float32)
            for key in JOINT_POSITION_KEYS.values()
        }
        out[FOLLOWER_COMMAND_TIMESTAMP] = specs.Array(shape=(), dtype=np.int64)
        return out

    @override
    def commands_spec(self) -> Dict[str, Any]:
        return {
            GOAL_POSITION_KEYS[j]: specs.BoundedArray(
                shape=(), dtype=np.float32, minimum=lo, maximum=hi
            )
            for j, (lo, hi) in JOINT_BOUNDS.items()
        }

    @override
    def get_measurements(self) -> Mapping[str, Any]:
        if self._arm is None:
            self.connect()
        if self._fault_error is not None:
            raise RuntimeError(f"Hardware worker faulted: {self._fault_error}") from self._fault_error
        st = self._arm.get_state(refresh=False, timeout=0.2).value
        if st is None:
            st = self._arm.get_status_now(timeout=0.4).value
        if st.faulted:
            raise RuntimeError(f"LiteArm faulted: {st.fault_detail}")
        gst = self._gripper.get_state(wait=False)
        grip_norm = float(np.clip(gst.position_mm / GRIPPER_WORK_STROKE_MM, 0.0, 1.0))

        meas: dict[str, np.generic] = {
            JOINT_POSITION_KEYS[j]: np.float32(val)
            for j, val in zip(ARM_JOINTS, st.q, strict=True)
        }
        meas[JOINT_POSITION_KEYS[GRIPPER_JOINT]] = np.float32(grip_norm)
        meas[FOLLOWER_COMMAND_TIMESTAMP] = np.int64(self._last_cmd_timestamp_ns)
        return meas

    @override
    def set_commands(self, commands: Mapping[str, gdmr_types.ArrayType]) -> None:
        if self._arm is None:
            self.connect()
        if not self._enable_motion:
            raise RuntimeError("LiteArmRealFollowerDevice initialized in read-only mode")
        if self._fault_error is not None:
            raise RuntimeError(f"Hardware worker faulted: {self._fault_error}") from self._fault_error

        q_goal = np.array(
            [
                float(
                    np.clip(
                        float(np.asarray(commands[GOAL_POSITION_KEYS[j]])),
                        JOINT_BOUNDS[j][0],
                        JOINT_BOUNDS[j][1],
                    )
                )
                for j in ARM_JOINTS
            ],
            dtype=np.float64,
        )
        g_norm = float(
            np.clip(float(np.asarray(commands[GOAL_POSITION_KEYS[GRIPPER_JOINT]])), 0.0, 1.0)
        )

        # Safety envelope pre-check BEFORE touching servo targets
        viol = self._safety.check_joints_safe(
            q_goal,
            gripper_norm=g_norm,
            prev_q=self._arm_target_q,
            max_step_rad=self._max_step_rad,
        )
        if viol is not None:
            raise RuntimeError(
                f"Blocked unsafe real-arm target ({viol.reason}: {viol.value:.4f} vs {viol.limit:.4f})"
            )

        with self._lock:
            self._arm_target_q = q_goal
            self._grip_target_mm = g_norm * GRIPPER_WORK_STROKE_MM
        self._last_cmd_timestamp_ns = time.time_ns()

    def close(self) -> None:
        self._stop.set()
        if self._arm_thread is not None:
            self._arm_thread.join(timeout=1.0)
            self._arm_thread = None
        if self._grip_thread is not None:
            self._grip_thread.join(timeout=1.0)
            self._grip_thread = None
        # Hold arm safely in current pose via movej before closing (never disable unsupported arm!)
        if self._arm is not None:
            try:
                if self._enable_motion and self._arm.get_state(refresh=True, timeout=0.2).value.enabled:
                    cur = list(self._arm.get_state(refresh=True, timeout=0.2).value.q)
                    self._arm.movej(cur, speed=0.1)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._arm.close()
                self._arm = None
        if self._gripper is not None:
            try:
                if self._enable_motion:
                    self._gripper.stop()
                    self._gripper.disable()
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._gripper.disconnect()
                self._gripper = None


def create_real_device_layer(
    *devices: reaf_device.Device,
    control_period_seconds: float = CONTROL_PERIOD_S,
) -> dl_module.DeviceLayer:
    """Builds REAF real DeviceLayer paced at 50 Hz (matching `yam/real/device.py`)."""
    trigger = (
        time_trigger.TimeTrigger(
            period=datetime.timedelta(seconds=control_period_seconds)
        )
        if control_period_seconds > 0
        else None
    )
    return dl_module.DeviceLayer(
        device_coordinator=device_sequence_coordinator.DeviceSequenceCoordinator(
            devices=list(devices), name=ROBOT
        ),
        commands_trigger=None,
        measurements_trigger=trigger,
    )
