"""Stdlib HTTP client for Jetson Thor SAM 3 Promptable Concept Segmentation service."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import json
import os
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import cv2
import numpy as np

DEFAULT_SAM3_SERVER_URL = os.environ.get("SAM3_SERVER_URL", "http://192.168.55.1:8765")


@dataclass(frozen=True)
class SAM3Detection:
    """Single SAM 3 instance segmentation detection returned by Thor server."""

    concept: str
    prompt: str
    score: float
    box_xyxy: tuple[float, float, float, float]
    area_px: int
    mask: np.ndarray | None  # boolean [H, W] array in original image frame


@dataclass(frozen=True)
class SAM3Response:
    """Structured response from Thor SAM 3 ``/segment`` endpoint."""

    width: int
    height: int
    detections: tuple[SAM3Detection, ...]
    timing_ms: dict[str, float]


def _encode_rgb_b64(rgb: np.ndarray, *, fmt: str = "jpeg", jpeg_quality: int = 95) -> str:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    if fmt == "png":
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise RuntimeError(f"Failed to encode RGB frame as {fmt}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_rgb_b64(img_b64: str) -> np.ndarray:
    raw = base64.b64decode(img_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode RGB image from Thor server")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_depth_u16_png_b64(depth_b64: str, depth_scale: float) -> np.ndarray:
    raw = base64.b64decode(depth_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    dep_u16 = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if dep_u16 is None:
        raise RuntimeError("Failed to decode uint16 depth PNG from Thor server")
    return dep_u16.astype(np.float32) * np.float32(depth_scale)


def _decode_mask_png_b64(mask_b64: str) -> np.ndarray:
    raw = base64.b64decode(mask_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError("Failed to decode PNG mask from SAM 3 server")
    return img > 127


class SAM3RemoteClient:
    """Persistent keep-alive HTTP client for Thor SAM 3 segmentation service."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 15.0,
        encode_fmt: str = "jpeg",
    ) -> None:
        url = (base_url or DEFAULT_SAM3_SERVER_URL).rstrip("/")
        parsed = urlparse(url)
        if not parsed.hostname:
            raise ValueError(f"Invalid SAM 3 server URL: {url!r}")
        self.base_url = url
        self.host = parsed.hostname
        self.port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        self.is_https = parsed.scheme == "https"
        self.prefix = parsed.path.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.encode_fmt = str(encode_fmt)
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.is_https:
                self._conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.timeout_s
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self.host, self.port, timeout=self.timeout_s
                )
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def _request_raw(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> bytes:
        payload_bytes = (
            json.dumps(body).encode("utf-8") if body is not None else None
        )
        headers = (
            {"Content-Type": "application/json", "Connection": "close"}
            if body is not None
            else {"Connection": "close"}
        )
        full_path = f"{self.prefix}{path}"
        with self._lock:
            for attempt in range(3):
                conn = self._get_conn()
                try:
                    conn.request(method, full_path, body=payload_bytes, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    try:
                        conn.close()
                    finally:
                        self._conn = None
                    if resp.status >= 400:
                        raise RuntimeError(
                            f"SAM3 server HTTP {resp.status}: {raw.decode('utf-8', 'replace')}"
                        )
                    return raw
                except (http.client.HTTPException, OSError):
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._conn = None
                    if attempt == 2:
                        raise
                    time.sleep(0.25 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def _request_json(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return json.loads(self._request_raw(method, path, body=body).decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def camera_info(self) -> dict[str, Any]:
        return self._request_json("GET", "/camera/info")

    def camera_frame(
        self, *, include_depth: bool = True, jpeg_quality: int = 92
    ) -> tuple[np.ndarray, np.ndarray | None]:
        q = f"/camera/frame?include_depth={1 if include_depth else 0}&jpeg_quality={int(jpeg_quality)}"
        res = self._request_json("GET", q)
        rgb = _decode_rgb_b64(res["rgb_jpeg_b64"])
        dep = (
            _decode_depth_u16_png_b64(res["depth_png_b64"], float(res["depth_scale"]))
            if include_depth and res.get("depth_png_b64")
            else None
        )
        return rgb, dep

    def camera_rgb_fast(self, *, jpeg_quality: int = 80) -> np.ndarray:
        raw = self._request_raw("GET", f"/camera/rgb?jpeg_quality={int(jpeg_quality)}")
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Failed to decode fast JPEG RGB from Thor")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def camera_segment(
        self,
        *,
        prompts: Sequence[str] = (),
        concept_prompts: Mapping[str, Sequence[str]] | None = None,
        score_threshold: float = 0.30,
        deduplicate_iou: float = 0.45,
        dedup_within_concept: bool = False,
        min_area_px: int = 100,
        max_area_frac: float = 0.75,
        crop_xyxy: Sequence[int] | None = None,
        return_masks: bool = True,
        include_rgb: bool = True,
        include_depth: bool = True,
        jpeg_quality: int = 92,
    ) -> tuple[np.ndarray | None, np.ndarray | None, SAM3Response]:
        """Captures aligned RGB-D directly on Thor and runs SAM 3 in one round-trip."""
        body: dict[str, Any] = {
            "prompts": [str(p) for p in prompts],
            "concept_prompts": (
                {str(k): [str(v) for v in vs] for k, vs in concept_prompts.items()}
                if concept_prompts
                else {}
            ),
            "score_threshold": float(score_threshold),
            "deduplicate_iou": float(deduplicate_iou),
            "dedup_within_concept": bool(dedup_within_concept),
            "min_area_px": int(min_area_px),
            "max_area_frac": float(max_area_frac),
            "crop_xyxy": [int(v) for v in crop_xyxy] if crop_xyxy is not None else None,
            "return_masks": bool(return_masks),
            "include_rgb": bool(include_rgb),
            "include_depth": bool(include_depth),
            "jpeg_quality": int(jpeg_quality),
        }
        res = self._request_json("POST", "/camera/segment", body)
        orig_w, orig_h = int(res["width"]), int(res["height"])
        rgb = _decode_rgb_b64(res["rgb_jpeg_b64"]) if res.get("rgb_jpeg_b64") else None
        dep = (
            _decode_depth_u16_png_b64(res["depth_png_b64"], float(res["depth_scale"]))
            if res.get("depth_png_b64")
            else None
        )
        dets = []
        for item in res.get("detections", []):
            mask = _decode_mask_png_b64(item["mask_png_b64"]) if item.get("mask_png_b64") else None
            bx = tuple(float(v) for v in item["box_xyxy"])
            dets.append(
                SAM3Detection(
                    concept=str(item["concept"]),
                    prompt=str(item["prompt"]),
                    score=float(item["score"]),
                    box_xyxy=bx,
                    area_px=int(item["area_px"]),
                    mask=mask,
                )
            )
        return (
            rgb,
            dep,
            SAM3Response(
                width=orig_w,
                height=orig_h,
                detections=tuple(dets),
                timing_ms={str(k): float(v) for k, v in res.get("timing_ms", {}).items()},
            ),
        )

    def segment(
        self,
        rgb: np.ndarray,
        *,
        prompts: Sequence[str] = (),
        concept_prompts: Mapping[str, Sequence[str]] | None = None,
        score_threshold: float = 0.30,
        deduplicate_iou: float = 0.45,
        dedup_within_concept: bool = False,
        min_area_px: int = 100,
        max_area_frac: float = 0.75,
        crop_xyxy: Sequence[int] | None = None,
        return_masks: bool = True,
    ) -> SAM3Response:
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        x_off, y_off = 0, 0
        send_rgb = rgb
        if crop_xyxy is not None and len(crop_xyxy) == 4:
            x0, y0, x1, y1 = [int(v) for v in crop_xyxy]
            x0 = max(0, min(orig_w - 2, x0))
            y0 = max(0, min(orig_h - 2, y0))
            x1 = max(x0 + 2, min(orig_w, x1))
            y1 = max(y0 + 2, min(orig_h, y1))
            send_rgb = rgb[y0:y1, x0:x1]
            x_off, y_off = x0, y0

        body: dict[str, Any] = {
            "image_b64": _encode_rgb_b64(send_rgb, fmt=self.encode_fmt),
            "prompts": [str(p) for p in prompts],
            "concept_prompts": (
                {str(k): [str(v) for v in vs] for k, vs in concept_prompts.items()}
                if concept_prompts
                else {}
            ),
            "score_threshold": float(score_threshold),
            "deduplicate_iou": float(deduplicate_iou),
            "dedup_within_concept": bool(dedup_within_concept),
            "min_area_px": int(min_area_px),
            "max_area_frac": float(max_area_frac),
            "return_masks": bool(return_masks),
        }

        res = self._request_json("POST", "/segment", body)
        crop_h, crop_w = int(send_rgb.shape[0]), int(send_rgb.shape[1])
        dets = []
        for item in res.get("detections", []):
            mask = None
            if item.get("mask_png_b64"):
                m_dec = _decode_mask_png_b64(item["mask_png_b64"])
                if x_off == 0 and y_off == 0 and m_dec.shape == (orig_h, orig_w):
                    mask = m_dec
                else:
                    full_m = np.zeros((orig_h, orig_w), dtype=bool)
                    full_m[y_off : y_off + crop_h, x_off : x_off + crop_w] = m_dec[:crop_h, :crop_w]
                    mask = full_m
            bx = tuple(float(v) for v in item["box_xyxy"])
            dets.append(
                SAM3Detection(
                    concept=str(item["concept"]),
                    prompt=str(item["prompt"]),
                    score=float(item["score"]),
                    box_xyxy=(bx[0] + x_off, bx[1] + y_off, bx[2] + x_off, bx[3] + y_off),
                    area_px=int(item["area_px"]),
                    mask=mask,
                )
            )
        return SAM3Response(
            width=orig_w,
            height=orig_h,
            detections=tuple(dets),
            timing_ms={str(k): float(v) for k, v in res.get("timing_ms", {}).items()},
        )
