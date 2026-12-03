"""Standalone RealSense D405 RGB-D HTTP service for Jetson Thor (zero PyTorch/CUDA).

Runs on port 8766 separately from the SAM 3 GPU server (8765) so librealsense2
alignment/filters and PyTorch CUDA contexts never contend or deadlock.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
import uvicorn


def _encode_rgb_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode RGB frame")
    return buf.tobytes()


def _encode_depth_png_b64(depth_u16: np.ndarray) -> str:
    ok, buf = cv2.imencode(
        ".png", np.ascontiguousarray(depth_u16, dtype=np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    if not ok:
        raise RuntimeError("Failed to PNG-encode depth frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class ThorD405Camera:
    def __init__(
        self,
        *,
        serial: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        enable_depth_filters: bool = True,
    ) -> None:
        self._serial_req = serial or None
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._enable_depth_filters = bool(enable_depth_filters)
        self._pipe = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_rgb: np.ndarray | None = None
        self._latest_depth_u16: np.ndarray | None = None
        self._latest_ts_ns: int = 0
        self._last_error: str = ""
        self.info: dict[str, Any] = {"connected": False}

    def start(self, timeout_s: float = 8.0) -> None:
        import pyrealsense2 as rs

        ctx = rs.context()
        devs = list(ctx.query_devices())
        if not devs:
            raise RuntimeError("No RealSense camera detected on Thor")
        serial_map = {d.get_info(rs.camera_info.serial_number): d for d in devs}
        target_serial = (
            self._serial_req
            if (self._serial_req and self._serial_req in serial_map)
            else devs[0].get_info(rs.camera_info.serial_number)
        )

        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(target_serial)
        cfg.enable_stream(rs.stream.color, self._width, self._height, rs.format.rgb8, self._fps)
        cfg.enable_stream(rs.stream.depth, self._width, self._height, rs.format.z16, self._fps)
        prof = pipe.start(cfg)
        self._pipe = pipe

        dev = prof.get_device()
        depth_sensor = dev.first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
        c_prof = prof.get_stream(rs.stream.color).as_video_stream_profile()
        intr = c_prof.get_intrinsics()
        self.info = {
            "connected": True,
            "camera_model": str(dev.get_info(rs.camera_info.name)),
            "camera_serial": str(dev.get_info(rs.camera_info.serial_number)),
            "firmware_version": str(dev.get_info(rs.camera_info.firmware_version)),
            "usb_type": str(dev.get_info(rs.camera_info.usb_type_descriptor)),
            "image_width": self._width,
            "image_height": self._height,
            "fps": self._fps,
            "depth_scale": depth_scale,
            "K": [
                [float(intr.fx), 0.0, float(intr.ppx)],
                [0.0, float(intr.fy), float(intr.ppy)],
                [0.0, 0.0, 1.0],
            ],
            "dist_coeffs": [float(c) for c in intr.coeffs],
            "distortion_model": str(intr.model).split(".")[-1],
        }

        align = rs.align(rs.stream.color)
        filters: list[Any] = []
        if self._enable_depth_filters:
            spatial = rs.spatial_filter()
            spatial.set_option(rs.option.filter_magnitude, 2)
            spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
            spatial.set_option(rs.option.filter_smooth_delta, 20)
            temporal = rs.temporal_filter()
            temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
            temporal.set_option(rs.option.filter_smooth_delta, 20)
            filters = [spatial, temporal]

        deadline = time.monotonic() + timeout_s
        for _ in range(10):
            wait_ms = max(1000, int((deadline - time.monotonic()) * 1000))
            fs = align.process(pipe.wait_for_frames(wait_ms))
            c_frm = fs.get_color_frame()
            d_frm = fs.get_depth_frame()
            if c_frm and d_frm:
                d_proc = d_frm
                for flt in filters:
                    d_proc = flt.process(d_proc)
                self._latest_rgb = np.array(np.asanyarray(c_frm.get_data()), dtype=np.uint8, copy=True)
                self._latest_depth_u16 = np.array(
                    np.asanyarray(d_proc.get_data()), dtype=np.uint16, copy=True
                )
                self._latest_ts_ns = time.time_ns()

        if self._latest_rgb is None or self._latest_depth_u16 is None:
            self.stop()
            raise RuntimeError("Thor D405 produced no aligned frames during warmup")

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(target_serial,), name="thor-d405", daemon=True
        )
        self._thread.start()

    def _build_align_and_filters(self) -> tuple[Any, list[Any]]:
        import pyrealsense2 as rs

        align = rs.align(rs.stream.color)
        filters: list[Any] = []
        if self._enable_depth_filters:
            spatial = rs.spatial_filter()
            spatial.set_option(rs.option.filter_magnitude, 2)
            spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
            spatial.set_option(rs.option.filter_smooth_delta, 20)
            temporal = rs.temporal_filter()
            temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
            temporal.set_option(rs.option.filter_smooth_delta, 20)
            filters = [spatial, temporal]
        return align, filters

    def _restart_pipeline(self, target_serial: str) -> tuple[Any, Any, list[Any]]:
        import pyrealsense2 as rs

        if self._pipe is not None:
            try:
                self._pipe.stop()
            except Exception:  # noqa: BLE001
                pass
            self._pipe = None
        time.sleep(0.5)
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(target_serial)
        cfg.enable_stream(rs.stream.color, self._width, self._height, rs.format.rgb8, self._fps)
        cfg.enable_stream(rs.stream.depth, self._width, self._height, rs.format.z16, self._fps)
        pipe.start(cfg)
        self._pipe = pipe
        align, filters = self._build_align_and_filters()
        print("[Thor-Camera] RealSense pipeline restarted cleanly.", flush=True)
        return pipe, align, filters

    def _loop(self, target_serial: str) -> None:
        pipe = self._pipe
        align, filters = self._build_align_and_filters()
        consecutive_errs = 0
        while not self._stop.is_set():
            try:
                if pipe is None:
                    pipe, align, filters = self._restart_pipeline(target_serial)
                fs = align.process(pipe.wait_for_frames(2000))
                c_frm = fs.get_color_frame()
                d_frm = fs.get_depth_frame()
                if not c_frm or not d_frm:
                    continue
                rgb = np.array(np.asanyarray(c_frm.get_data()), dtype=np.uint8, copy=True)
                d_proc = d_frm
                for flt in filters:
                    d_proc = flt.process(d_proc)
                dep_u16 = np.array(np.asanyarray(d_proc.get_data()), dtype=np.uint16, copy=True)
                ts_ns = time.time_ns()
                with self._lock:
                    self._latest_rgb = rgb
                    self._latest_depth_u16 = dep_u16
                    self._latest_ts_ns = ts_ns
                consecutive_errs = 0
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                consecutive_errs += 1
                if consecutive_errs >= 3:
                    print(
                        f"[Thor-Camera] Stream stalled ({consecutive_errs} errors: {exc}); "
                        "auto-restarting D405 pipeline...",
                        flush=True,
                    )
                    try:
                        pipe, align, filters = self._restart_pipeline(target_serial)
                        consecutive_errs = 0
                    except Exception as rexc:  # noqa: BLE001
                        self._last_error = f"restart failed: {rexc}"
                        pipe = None
                        time.sleep(1.0)
                else:
                    time.sleep(0.05)

    def frame_age_s(self) -> float:
        with self._lock:
            if self._latest_ts_ns <= 0:
                return float("inf")
            return max(0.0, (time.time_ns() - self._latest_ts_ns) / 1e9)

    def get_latest(self, *, max_age_s: float = 3.0) -> tuple[np.ndarray, np.ndarray, int]:
        with self._lock:
            if self._latest_rgb is None or self._latest_depth_u16 is None:
                raise RuntimeError(f"Thor camera buffer empty ({self._last_error})")
            age_s = max(0.0, (time.time_ns() - self._latest_ts_ns) / 1e9)
            if age_s > max_age_s:
                raise RuntimeError(
                    f"Thor camera frame stale ({age_s:.1f}s > {max_age_s:.1f}s; last_err={self._last_error})"
                )
            return self._latest_rgb.copy(), self._latest_depth_u16.copy(), self._latest_ts_ns

    def get_latest_rgb(self, *, max_age_s: float = 3.0) -> tuple[np.ndarray, int]:
        with self._lock:
            if self._latest_rgb is None:
                raise RuntimeError(f"Thor camera RGB empty ({self._last_error})")
            age_s = max(0.0, (time.time_ns() - self._latest_ts_ns) / 1e9)
            if age_s > max_age_s:
                raise RuntimeError(
                    f"Thor camera RGB stale ({age_s:.1f}s > {max_age_s:.1f}s; last_err={self._last_error})"
                )
            return self._latest_rgb.copy(), self._latest_ts_ns

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pipe is not None:
            try:
                self._pipe.stop()
            finally:
                self._pipe = None
        self.info["connected"] = False


_CAM: ThorD405Camera | None = None


def create_app() -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette):
        global _CAM
        cam = ThorD405Camera(
            serial=os.environ.get("REALSENSE_SERIAL") or None,
            width=int(os.environ.get("REALSENSE_WIDTH", "1280")),
            height=int(os.environ.get("REALSENSE_HEIGHT", "720")),
            fps=int(os.environ.get("REALSENSE_FPS", "30")),
            enable_depth_filters=os.environ.get("REALSENSE_DEPTH_FILTERS", "1") != "0",
        )
        cam.start()
        _CAM = cam
        print(
            f"[Thor-Camera] Ready: {cam.info['camera_model']} ({cam.info['camera_serial']}) "
            f"{cam.info['image_width']}x{cam.info['image_height']}@{cam.info['fps']}fps",
            flush=True,
        )
        try:
            yield
        finally:
            if _CAM is not None:
                _CAM.stop()
                _CAM = None

    async def health(_request: Request) -> JSONResponse:
        if _CAM is None or not _CAM.info.get("connected"):
            return JSONResponse({"status": "starting", "connected": False}, status_code=503)
        age_s = _CAM.frame_age_s()
        if age_s > 3.0:
            return JSONResponse(
                {
                    "status": "stale",
                    "connected": False,
                    "frame_age_s": round(age_s, 2),
                    "last_error": _CAM._last_error,
                },
                status_code=503,
            )
        return JSONResponse({"status": "ok", "frame_age_s": round(age_s, 3), **_CAM.info})

    async def camera_info(_request: Request) -> JSONResponse:
        if _CAM is None or not _CAM.info.get("connected"):
            return JSONResponse({"connected": False}, status_code=503)
        age_s = _CAM.frame_age_s()
        if age_s > 3.0:
            return JSONResponse(
                {"connected": False, "frame_age_s": round(age_s, 2), "error": _CAM._last_error},
                status_code=503,
            )
        return JSONResponse({"frame_age_s": round(age_s, 3), **_CAM.info})

    async def camera_frame(request: Request) -> JSONResponse:
        if _CAM is None or not _CAM.info.get("connected"):
            return JSONResponse({"error": "camera not ready"}, status_code=503)
        inc_depth = request.query_params.get("include_depth", "1") != "0"
        jpeg_q = int(request.query_params.get("jpeg_quality", "92"))
        try:
            rgb, dep_u16, ts_ns = _CAM.get_latest()
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        out: dict[str, Any] = {
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "depth_scale": float(_CAM.info["depth_scale"]),
            "timestamp_ns": ts_ns,
            "rgb_jpeg_b64": base64.b64encode(_encode_rgb_jpeg(rgb, quality=jpeg_q)).decode("ascii"),
        }
        if inc_depth:
            out["depth_png_b64"] = _encode_depth_png_b64(dep_u16)
        return JSONResponse(out)

    async def camera_rgb(request: Request) -> Response:
        if _CAM is None or not _CAM.info.get("connected"):
            return JSONResponse({"error": "camera not ready"}, status_code=503)
        jpeg_q = int(request.query_params.get("jpeg_quality", "80"))
        try:
            rgb, _ = _CAM.get_latest_rgb()
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        return Response(content=_encode_rgb_jpeg(rgb, quality=jpeg_q), media_type="image/jpeg")

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/camera/info", camera_info, methods=["GET"]),
            Route("/camera/frame", camera_frame, methods=["GET"]),
            Route("/camera/rgb", camera_rgb, methods=["GET"]),
        ],
        lifespan=lifespan,
    )


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("CAMERA_HOST", "0.0.0.0")
    port = int(os.environ.get("CAMERA_PORT", "8766"))
    uvicorn.run(app, host=host, port=port, log_level="warning")
