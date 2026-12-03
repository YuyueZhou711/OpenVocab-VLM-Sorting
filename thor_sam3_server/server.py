"""SAM 3 Promptable Concept Segmentation (PCS) HTTP service for Jetson Thor.

Runs Meta's SAM 3 image model (``build_sam3_image_model`` + ``Sam3Processor``)
resident on Jetson Thor GPU using ``bfloat16`` autocast, caching visual
features once per incoming image and caching text-encoder embeddings across
requests. Designed to be queried over LAN / USB-Ethernet by workstation or
robot controllers.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from contextlib import asynccontextmanager
import io
import os
import threading
import time
from typing import Any
import warnings

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
import torch
import uvicorn

DEFAULT_CKPT = (
    "/home/nextform/PyRUA/PyRUA-Lean/integrations/xpolicylab/"
    "PyRUA_Lean/checkpoints/sam3.pt"
)


class SegmentRequest(BaseModel):
    image_b64: str
    prompts: list[str] = Field(default_factory=list)
    concept_prompts: dict[str, list[str]] = Field(default_factory=dict)
    score_threshold: float = 0.30
    deduplicate_iou: float = 0.45
    dedup_within_concept: bool = False
    min_area_px: int = 100
    max_area_frac: float = 0.75
    crop_xyxy: list[int] | None = None
    return_masks: bool = True


class CameraSegmentRequest(BaseModel):
    prompts: list[str] = Field(default_factory=list)
    concept_prompts: dict[str, list[str]] = Field(default_factory=dict)
    score_threshold: float = 0.30
    deduplicate_iou: float = 0.45
    dedup_within_concept: bool = False
    min_area_px: int = 100
    max_area_frac: float = 0.75
    crop_xyxy: list[int] | None = None
    return_masks: bool = True
    include_rgb: bool = True
    include_depth: bool = True
    jpeg_quality: int = 92


def _encode_rgb_jpeg_bytes(rgb: np.ndarray, quality: int = 92) -> bytes:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode RGB frame")
    return buf.tobytes()


def _encode_depth_u16_png_b64(depth_u16: np.ndarray) -> str:
    ok, buf = cv2.imencode(
        ".png", np.ascontiguousarray(depth_u16, dtype=np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    if not ok:
        raise RuntimeError("Failed to PNG-encode uint16 depth frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class ThorRealSenseCamera:
    """Thread-safe RealSense RGB-D reader running directly on Jetson Thor."""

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

    def start(self, timeout_s: float = 8.0) -> bool:
        try:
            import pyrealsense2 as rs
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"pyrealsense2 unavailable: {exc}"
            return False

        ctx = rs.context()
        devs = list(ctx.query_devices())
        if not devs:
            self._last_error = "No RealSense camera detected on Thor"
            return False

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
        k_mat = [
            [float(intr.fx), 0.0, float(intr.ppx)],
            [0.0, float(intr.fy), float(intr.ppy)],
            [0.0, 0.0, 1.0],
        ]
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
            "K": k_mat,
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
        use_align = True
        for _ in range(10):
            wait_ms = max(1000, int((deadline - time.monotonic()) * 1000))
            raw_fs = pipe.wait_for_frames(wait_ms)
            if use_align:
                try:
                    fs = align.process(raw_fs)
                except Exception as exc:  # noqa: BLE001
                    print(f"[SAM3-Server] rs.align fallback to native D405 stream ({exc})", flush=True)
                    use_align = False
                    fs = raw_fs
            else:
                fs = raw_fs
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
            self._last_error = "RealSense produced no aligned frames during warmup"
            return False

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(pipe, align if use_align else None, filters),
            name="thor-realsense-reader",
            daemon=True,
        )
        self._thread.start()
        return True

    def _capture_loop(self, pipe: Any, align: Any, filters: list[Any]) -> None:
        while not self._stop.is_set():
            try:
                raw_fs = pipe.wait_for_frames(2000)
                if align is not None:
                    try:
                        fs = align.process(raw_fs)
                    except Exception:  # noqa: BLE001
                        align = None
                        fs = raw_fs
                else:
                    fs = raw_fs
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
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                time.sleep(0.02)

    def get_latest(self) -> tuple[np.ndarray, np.ndarray, int]:
        with self._lock:
            if self._latest_rgb is None or self._latest_depth_u16 is None:
                raise RuntimeError(f"Thor camera buffer empty ({self._last_error})")
            return self._latest_rgb.copy(), self._latest_depth_u16.copy(), self._latest_ts_ns

    def get_latest_rgb(self) -> tuple[np.ndarray, int]:
        with self._lock:
            if self._latest_rgb is None:
                raise RuntimeError(f"Thor camera RGB buffer empty ({self._last_error})")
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


def _decode_image_b64(image_b64: str) -> np.ndarray:
    raw = base64.b64decode(image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(pil, dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _encode_mask_png_b64(mask_u8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", mask_u8, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed to PNG-encode binary mask")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(inter / max(1, union))


class Sam3ConceptEngine:
    """Thread-safe resident SAM 3 image engine with cached text embeddings."""

    def __init__(
        self,
        checkpoint_path: str,
        *,
        default_threshold: float = 0.30,
        max_cached_prompts: int = 256,
        compile_model: bool = False,
    ) -> None:
        from sam3.model import box_ops
        from sam3.model.data_misc import FindStage, interpolate
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._box_ops = box_ops
        self._FindStage = FindStage
        self._interpolate = interpolate

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Thor SAM 3 server")
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint_path}")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(0)

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = build_sam3_image_model(
                device="cuda",
                checkpoint_path=checkpoint_path,
                load_from_HF=False,
                compile=compile_model,
            )
        self.processor = Sam3Processor(
            self.model,
            device="cuda",
            confidence_threshold=float(default_threshold),
        )
        self.checkpoint_path = checkpoint_path
        self.device_name = torch.cuda.get_device_name(0)
        self.load_s = time.perf_counter() - t0
        self.max_cached_prompts = int(max_cached_prompts)
        self._text_cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()
        self._lock = threading.Lock()
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.segment_concepts(
            dummy,
            concept_prompts={"object": ["object"]},
            score_threshold=0.99,
            return_masks=False,
        )

    def _get_text_outputs(self, prompt: str) -> dict[str, torch.Tensor]:
        key = prompt.strip()
        cached = self._text_cache.get(key)
        if cached is not None:
            self._text_cache.move_to_end(key)
            return cached
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            txt_out = self.model.backbone.forward_text([key], device="cuda")
        self._text_cache[key] = txt_out
        while len(self._text_cache) > self.max_cached_prompts:
            self._text_cache.popitem(last=False)
        return txt_out

    def segment_concepts(
        self,
        rgb: np.ndarray,
        *,
        prompts: list[str] | None = None,
        concept_prompts: dict[str, list[str]] | None = None,
        score_threshold: float = 0.30,
        deduplicate_iou: float = 0.45,
        dedup_within_concept: bool = False,
        min_area_px: int = 100,
        max_area_frac: float = 0.75,
        crop_xyxy: list[int] | None = None,
        return_masks: bool = True,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])

        x_off, y_off = 0, 0
        work_rgb = rgb
        if crop_xyxy is not None and len(crop_xyxy) == 4:
            x0, y0, x1, y1 = [int(v) for v in crop_xyxy]
            x0 = max(0, min(orig_w - 2, x0))
            y0 = max(0, min(orig_h - 2, y0))
            x1 = max(x0 + 2, min(orig_w, x1))
            y1 = max(y0 + 2, min(orig_h, y1))
            work_rgb = rgb[y0:y1, x0:x1]
            x_off, y_off = x0, y0

        work_h, work_w = int(work_rgb.shape[0]), int(work_rgb.shape[1])
        pil_img = Image.fromarray(np.ascontiguousarray(work_rgb))

        prompt_pairs: list[tuple[str, str]] = []
        if concept_prompts:
            for concept, plist in concept_prompts.items():
                for pr in plist:
                    s = str(pr).strip()
                    if s:
                        prompt_pairs.append((str(concept), s))
        if prompts:
            for pr in prompts:
                s = str(pr).strip()
                if s:
                    prompt_pairs.append((s, s))
        if not prompt_pairs:
            return {
                "width": orig_w,
                "height": orig_h,
                "detections": [],
                "timing_ms": {"total": round((time.perf_counter() - t_start) * 1000.0, 2)},
            }

        need_masks = bool(return_masks) or (float(deduplicate_iou) > 0.0)
        raw_candidates: list[dict[str, Any]] = []
        with self._lock, torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t_img0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = self.processor.set_image(pil_img)
                base_backbone = dict(state["backbone_out"])
                t_img1 = time.perf_counter()

                scale_fct = torch.tensor(
                    [work_w, work_h, work_w, work_h],
                    device="cuda",
                    dtype=torch.float32,
                )
                max_area = int(float(max_area_frac) * work_h * work_w)
                for concept, prompt_text in prompt_pairs:
                    txt_out = self._get_text_outputs(prompt_text)
                    bo = dict(base_backbone)
                    bo.update(txt_out)
                    geom_prompt = self.model._get_dummy_prompt()
                    outputs = self.model.forward_grounding(
                        backbone_out=bo,
                        find_input=self.processor.find_stage,
                        geometric_prompt=geom_prompt,
                        find_target=None,
                    )

                    out_logits = outputs["pred_logits"]
                    presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
                    out_probs = (out_logits.sigmoid() * presence).squeeze(-1)
                    keep = out_probs > float(score_threshold)
                    if not torch.any(keep):
                        continue

                    kept_scores = out_probs[keep].detach().float().cpu().numpy()
                    kept_boxes_cxcywh = outputs["pred_boxes"][keep].float()
                    kept_boxes = (
                        (self._box_ops.box_cxcywh_to_xyxy(kept_boxes_cxcywh) * scale_fct[None, :])
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    kept_masks: np.ndarray | None = None
                    if need_masks:
                        km = outputs["pred_masks"][keep].unsqueeze(1)
                        km = self._interpolate(
                            km,
                            (work_h, work_w),
                            mode="bilinear",
                            align_corners=False,
                        ).sigmoid()
                        kept_masks = (km.squeeze(1) > 0.5).detach().cpu().numpy()

                    for i in range(int(kept_scores.shape[0])):
                        sc = float(kept_scores[i])
                        bx0, by0, bx1, by1 = [float(v) for v in kept_boxes[i]]
                        if kept_masks is not None:
                            m_crop = kept_masks[i]
                            area = int(np.count_nonzero(m_crop))
                        else:
                            m_crop = None
                            area = int(max(0.0, bx1 - bx0) * max(0.0, by1 - by0))
                        if area < int(min_area_px) or area > max_area:
                            continue
                        raw_candidates.append(
                            {
                                "concept": concept,
                                "prompt": prompt_text,
                                "score": sc,
                                "box_xyxy": [
                                    round(bx0 + x_off, 2),
                                    round(by0 + y_off, 2),
                                    round(bx1 + x_off, 2),
                                    round(by1 + y_off, 2),
                                ],
                                "area_px": area,
                                "_mask_crop": m_crop,
                            }
                        )
            torch.cuda.synchronize()
            t_gnd1 = time.perf_counter()

        # Instance deduplication: global cross-concept NMS by default, or within-concept
        # grouped NMS when `dedup_within_concept=True` (isolates box vs item prompt groups
        # while suppressing duplicate masks across open-vocab item prompts before PNG encoding).
        raw_candidates.sort(key=lambda d: d["score"], reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in raw_candidates:
            m_cand = cand["_mask_crop"]
            if deduplicate_iou > 0.0 and m_cand is not None:
                dup = False
                cand_concept = cand["concept"]
                for prev in kept:
                    if dedup_within_concept and prev["concept"] != cand_concept:
                        continue
                    if _mask_iou(m_cand, prev["_mask_crop"]) >= float(deduplicate_iou):
                        dup = True
                        break
                if dup:
                    continue
            kept.append(cand)

        detections: list[dict[str, Any]] = []
        for cand in kept:
            m_crop = cand.pop("_mask_crop")
            if return_masks and m_crop is not None:
                if work_rgb is rgb:
                    full_mask_u8 = (m_crop.astype(np.uint8)) * 255
                else:
                    full_mask_u8 = np.zeros((orig_h, orig_w), dtype=np.uint8)
                    full_mask_u8[y_off : y_off + work_h, x_off : x_off + work_w] = (
                        m_crop.astype(np.uint8)
                    ) * 255
                cand["mask_png_b64"] = _encode_mask_png_b64(full_mask_u8)
            cand["score"] = round(float(cand["score"]), 4)
            detections.append(cand)

        t_end = time.perf_counter()
        return {
            "width": orig_w,
            "height": orig_h,
            "num_prompts": len(prompt_pairs),
            "detections": detections,
            "timing_ms": {
                "encode_image": round((t_img1 - t_img0) * 1000.0, 2),
                "grounding": round((t_gnd1 - t_img1) * 1000.0, 2),
                "total": round((t_end - t_start) * 1000.0, 2),
            },
        }


_ENGINE: Sam3ConceptEngine | None = None
_CAMERA: ThorRealSenseCamera | None = None


def create_app() -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette):
        global _ENGINE, _CAMERA
        ckpt = os.environ.get("SAM3_CHECKPOINT_PATH", DEFAULT_CKPT)
        thresh = float(os.environ.get("SAM3_DEFAULT_SCORE", "0.30"))
        compile_m = os.environ.get("SAM3_COMPILE", "0") == "1"
        _ENGINE = Sam3ConceptEngine(
            ckpt,
            default_threshold=thresh,
            compile_model=compile_m,
        )
        print(
            f"[SAM3-Server] Ready on {_ENGINE.device_name} "
            f"(load={_ENGINE.load_s:.2f}s, ckpt={_ENGINE.checkpoint_path})",
            flush=True,
        )
        if os.environ.get("SAM3_ENABLE_CAMERA", "1") != "0":
            cam = ThorRealSenseCamera(
                serial=os.environ.get("REALSENSE_SERIAL") or None,
                width=int(os.environ.get("REALSENSE_WIDTH", "1280")),
                height=int(os.environ.get("REALSENSE_HEIGHT", "720")),
                fps=int(os.environ.get("REALSENSE_FPS", "30")),
                enable_depth_filters=os.environ.get("REALSENSE_DEPTH_FILTERS", "1") != "0",
            )
            if cam.start():
                _CAMERA = cam
                print(
                    f"[SAM3-Server] Camera ready: {cam.info.get('camera_model')} "
                    f"(serial={cam.info.get('camera_serial')}, "
                    f"{cam.info.get('image_width')}x{cam.info.get('image_height')}@{cam.info.get('fps')}fps)",
                    flush=True,
                )
            else:
                print(f"[SAM3-Server] Camera not attached/started: {cam._last_error}", flush=True)
        try:
            yield
        finally:
            if _CAMERA is not None:
                _CAMERA.stop()
                _CAMERA = None

    async def health(_request: Request) -> JSONResponse:
        if _ENGINE is None:
            return JSONResponse({"status": "starting"}, status_code=503)
        return JSONResponse(
            {
                "status": "ok",
                "model": "sam3",
                "checkpoint": _ENGINE.checkpoint_path,
                "device": _ENGINE.device_name,
                "cached_prompts": len(_ENGINE._text_cache),
                "camera_connected": bool(_CAMERA is not None and _CAMERA.info.get("connected")),
                "camera_serial": _CAMERA.info.get("camera_serial", "") if _CAMERA is not None else "",
            }
        )

    async def camera_info(_request: Request) -> JSONResponse:
        if _CAMERA is None or not _CAMERA.info.get("connected"):
            return JSONResponse({"connected": False, "error": "Thor camera not connected"}, status_code=503)
        return JSONResponse(_CAMERA.info)

    async def camera_frame(request: Request) -> JSONResponse:
        if _CAMERA is None or not _CAMERA.info.get("connected"):
            return JSONResponse({"error": "Thor camera not connected"}, status_code=503)
        inc_depth = request.query_params.get("include_depth", "1") != "0"
        jpeg_q = int(request.query_params.get("jpeg_quality", "92"))
        rgb, dep_u16, ts_ns = _CAMERA.get_latest()
        out: dict[str, Any] = {
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "depth_scale": float(_CAMERA.info["depth_scale"]),
            "timestamp_ns": ts_ns,
            "rgb_jpeg_b64": base64.b64encode(_encode_rgb_jpeg_bytes(rgb, quality=jpeg_q)).decode("ascii"),
        }
        if inc_depth:
            out["depth_png_b64"] = _encode_depth_u16_png_b64(dep_u16)
        return JSONResponse(out)

    async def camera_rgb(request: Request) -> Response:
        if _CAMERA is None or not _CAMERA.info.get("connected"):
            return JSONResponse({"error": "Thor camera not connected"}, status_code=503)
        jpeg_q = int(request.query_params.get("jpeg_quality", "85"))
        rgb, _ = _CAMERA.get_latest_rgb()
        return Response(content=_encode_rgb_jpeg_bytes(rgb, quality=jpeg_q), media_type="image/jpeg")

    async def camera_segment(request: Request) -> JSONResponse:
        if _ENGINE is None:
            return JSONResponse({"error": "engine not ready"}, status_code=503)
        if _CAMERA is None or not _CAMERA.info.get("connected"):
            return JSONResponse({"error": "Thor camera not connected"}, status_code=503)
        payload = await request.json()
        req = CameraSegmentRequest(**payload)
        rgb, dep_u16, ts_ns = _CAMERA.get_latest()
        res = _ENGINE.segment_concepts(
            rgb,
            prompts=req.prompts,
            concept_prompts=req.concept_prompts,
            score_threshold=req.score_threshold,
            deduplicate_iou=req.deduplicate_iou,
            dedup_within_concept=req.dedup_within_concept,
            min_area_px=req.min_area_px,
            max_area_frac=req.max_area_frac,
            crop_xyxy=req.crop_xyxy,
            return_masks=req.return_masks,
        )
        res["depth_scale"] = float(_CAMERA.info["depth_scale"])
        res["timestamp_ns"] = ts_ns
        if req.include_rgb:
            res["rgb_jpeg_b64"] = base64.b64encode(
                _encode_rgb_jpeg_bytes(rgb, quality=req.jpeg_quality)
            ).decode("ascii")
        if req.include_depth:
            res["depth_png_b64"] = _encode_depth_u16_png_b64(dep_u16)
        return JSONResponse(res)

    async def segment(request: Request) -> JSONResponse:
        if _ENGINE is None:
            return JSONResponse({"error": "engine not ready"}, status_code=503)
        payload = await request.json()
        req = SegmentRequest(**payload)
        rgb = _decode_image_b64(req.image_b64)
        res = _ENGINE.segment_concepts(
            rgb,
            prompts=req.prompts,
            concept_prompts=req.concept_prompts,
            score_threshold=req.score_threshold,
            deduplicate_iou=req.deduplicate_iou,
            dedup_within_concept=req.dedup_within_concept,
            min_area_px=req.min_area_px,
            max_area_frac=req.max_area_frac,
            crop_xyxy=req.crop_xyxy,
            return_masks=req.return_masks,
        )
        return JSONResponse(res)

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/segment", segment, methods=["POST"]),
            Route("/camera/info", camera_info, methods=["GET"]),
            Route("/camera/frame", camera_frame, methods=["GET"]),
            Route("/camera/rgb", camera_rgb, methods=["GET"]),
            Route("/camera/segment", camera_segment, methods=["POST"]),
        ],
        lifespan=lifespan,
    )


app = create_app()


def main() -> None:
    host = os.environ.get("SAM3_HOST", "0.0.0.0")
    port = int(os.environ.get("SAM3_PORT", "8765"))
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
