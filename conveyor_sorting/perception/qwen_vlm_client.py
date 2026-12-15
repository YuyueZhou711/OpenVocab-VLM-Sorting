"""Stdlib HTTP client and Set-of-Mark (SoM) batch classifier for Thor Qwen3.5-9B (:8767).

Enables open-vocabulary tabletop object understanding and autonomous box routing
without relying on hardcoded item prompt-to-box rules (e.g. ``DEFAULT_SORT_RULES``):

  1. SAM 3 segments foreground objects class-agnostically -> binary masks.
  2. ``build_som_crop_grid`` composes high-resolution numbered crop tiles (``#1..#N``)
     with contour outlines into one compact RGB image.
  3. ``QwenVLMRemoteClient.classify_and_route_batch`` queries Jetson Thor Qwen3.5-9B
     (``/v1/chat/completions``, ``enable_thinking=false``) in a single forward pass to
     identify each object's real name, semantic category, and target sorting box
     (or ``"skip"`` for non-object background artifacts).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import json
import math
import os
import re
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import cv2
import numpy as np

DEFAULT_QWEN_SERVER_URL = os.environ.get("QWEN_SERVER_URL", "http://192.168.55.1:8767")

DEFAULT_OPEN_VOCAB_ITEM_PROMPTS: tuple[str, ...] = (
    "small object",
    "object",
    "item",
    "tool",
    "container",
    "toy",
    "electronics",
    "food",
    "pen",
    "bottle",
)

# Physical container descriptions ONLY — zero hardcoded item-category restrictions!
# Qwen3.5-9B autonomously discovers semantic clusters from whatever objects are on the table.
DEFAULT_BOX_DESCRIPTIONS: dict[str, str] = {
    "white_box": "white open rectangular box (physical container only; no predefined item type)",
    "brown_box": "brown cardboard open box (physical container only; no predefined item type)",
}


@dataclass(frozen=True)
class VLMObjectClassification:
    """Open-vocabulary semantic recognition and routing decision for one segmented object."""

    index: int  # 1-based Set-of-Mark tile ID
    object_name: str
    category: str
    target_box: str  # valid box key or "" (skip / non-object)
    confidence: float
    reason: str = ""


@dataclass(frozen=True)
class VLMBatchResult:
    """Structured batch response from Qwen3.5-9B Set-of-Mark classification."""

    classifications: dict[int, VLMObjectClassification]
    raw_text: str
    wall_ms: float
    server_timing_ms: dict[str, float]
    som_montage_rgb: np.ndarray | None = None
    box_themes: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.box_themes is None:
            object.__setattr__(self, "box_themes", {})


def _encode_rgb_jpeg_b64(rgb: np.ndarray, quality: int = 92) -> str:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode RGB image for Qwen VLM")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_som_crop_grid(
    rgb: np.ndarray,
    objects: Sequence[tuple[int, np.ndarray | None, tuple[float, float]]],
    *,
    tile_size: int = 224,
    pad_frac: float = 0.25,
    pad_min_px: int = 22,
) -> np.ndarray:
    """Builds a compact numbered Set-of-Mark crop montage (`#1..#N`) for single-shot VLM inference.

    Args:
        rgb: Full camera RGB image ``(H, W, 3)`` uint8.
        objects: Sequence of ``(index_1based, mask_bool_or_none, centroid_uv)``.
        tile_size: Square pixel resolution per crop tile.
        pad_frac: Fractional padding around object bounding box.
        pad_min_px: Minimum pixel padding around object bounding box.
    """
    n = len(objects)
    if n == 0:
        return np.zeros((tile_size, tile_size, 3), dtype=np.uint8)

    h_img, w_img = rgb.shape[:2]
    cols = min(3, max(1, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))
    canvas = np.full((rows * tile_size, cols * tile_size, 3), 24, dtype=np.uint8)

    for pos, (idx_1b, mask_bool, centroid_uv) in enumerate(objects):
        if mask_bool is not None and np.any(mask_bool):
            ys, xs = np.where(mask_bool)
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
        else:
            cu, cv_i = int(round(centroid_uv[0])), int(round(centroid_uv[1]))
            x1, x2 = max(0, cu - 45), min(w_img - 1, cu + 45)
            y1, y2 = max(0, cv_i - 45), min(h_img - 1, cv_i + 45)

        bw = max(16, x2 - x1 + 1)
        bh = max(16, y2 - y1 + 1)
        side = int(round(max(bw, bh) * (1.0 + 2.0 * pad_frac)))
        side = max(side, max(bw, bh) + 2 * pad_min_px)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        rx1 = max(0, int(round(cx - 0.5 * side)))
        ry1 = max(0, int(round(cy - 0.5 * side)))
        rx2 = min(w_img, int(round(cx + 0.5 * side)))
        ry2 = min(h_img, int(round(cy + 0.5 * side)))

        crop = rgb[ry1:ry2, rx1:rx2].copy()
        if mask_bool is not None and np.any(mask_bool):
            crop_m = mask_bool[ry1:ry2, rx1:rx2].astype(np.uint8) * 255
            contours, _ = cv2.findContours(crop_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                # Subtle bright-green outline highlights the exact segmented object inside the crop
                cv2.drawContours(crop, contours, -1, (0, 235, 80), 2, cv2.LINE_AA)

        # Aspect-preserving letterbox into tile_size x tile_size
        ch, cw = crop.shape[:2]
        scale = float(tile_size - 4) / float(max(1, max(ch, cw)))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        tile = np.full((tile_size, tile_size, 3), 24, dtype=np.uint8)
        ox = (tile_size - nw) // 2
        oy = (tile_size - nh) // 2
        tile[oy : oy + nh, ox : ox + nw] = resized

        # Crisp tile border & high-contrast ID badge "#k"
        cv2.rectangle(tile, (0, 0), (tile_size - 1, tile_size - 1), (90, 90, 100), 2)
        badge = f"#{idx_1b}"
        cv2.rectangle(tile, (4, 4), (58, 36), (15, 15, 20), -1)
        cv2.rectangle(tile, (4, 4), (58, 36), (255, 220, 40), 2)
        cv2.putText(
            tile,
            badge,
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (255, 235, 60),
            2,
            cv2.LINE_AA,
        )

        r = pos // cols
        c = pos % cols
        canvas[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size] = tile

    return canvas


def _match_box_key(raw_box: str, valid_map: Mapping[str, str]) -> str:
    raw_box_lc = raw_box.strip().lower()
    if raw_box_lc in ("", "skip", "none", "null", "ignore", "background"):
        return ""
    if raw_box_lc in valid_map:
        return valid_map[raw_box_lc]
    for k_lc, k_orig in valid_map.items():
        if k_lc in raw_box_lc or raw_box_lc in k_lc:
            return k_orig
    return ""


def _parse_compact_pipe_response(
    text: str,
    valid_map: Mapping[str, str],
    expected_set: set[int],
) -> tuple[dict[int, VLMObjectClassification], dict[str, str]]:
    """Parses ultra-compact single-line VLM format:

    ``T:white_box=Electronics;brown_box=Stationery``
    ``1|Pen|Stationery|brown_box`` (optional 5th field ``|0.98``)
    """
    out: dict[int, VLMObjectClassification] = {}
    box_themes: dict[str, str] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Theme line: "T:white_box=Electronics;brown_box=Stationery" or "T|white_box=...|..."
        if re.match(r"^(?:T|THEMES?)\s*[:|]", line, flags=re.IGNORECASE):
            body = re.sub(r"^(?:T|THEMES?)\s*[:|]\s*", "", line, flags=re.IGNORECASE)
            for part in re.split(r"[;|,]", body):
                if "=" not in part and ":" not in part:
                    continue
                sep = "=" if "=" in part else ":"
                tk, tv = part.split(sep, 1)
                bk = _match_box_key(tk, valid_map)
                tv_s = tv.strip().strip('"').strip("'")
                if bk and tv_s:
                    box_themes[bk] = tv_s
            continue

        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            continue
        raw_id = parts[0].lstrip("#").strip()
        try:
            idx = int(raw_id)
        except ValueError:
            continue
        if expected_set and idx not in expected_set:
            continue

        name = parts[1].strip().strip('"') or "object"
        if len(parts) == 3:
            cat = name
            box_key = _match_box_key(parts[2].strip().strip('"'), valid_map)
            conf = 0.95
        else:
            cat = parts[2].strip().strip('"') or "other"
            box_key = _match_box_key(parts[3].strip().strip('"'), valid_map)
            conf = 0.95
            if len(parts) >= 5 and parts[4]:
                try:
                    conf = float(parts[4])
                except ValueError:
                    conf = 0.95
        conf = float(np.clip(conf, 0.0, 1.0))
        out[idx] = VLMObjectClassification(
            index=idx,
            object_name=name,
            category=cat,
            target_box=box_key,
            confidence=conf,
        )

    return out, box_themes


def parse_vlm_batch_response(
    raw_text: str,
    valid_box_keys: Sequence[str],
    expected_ids: Sequence[int],
) -> tuple[dict[int, VLMObjectClassification], dict[str, str]]:
    """Robustly extracts per-object classifications and self-discovered ``box_themes``.

    Supports both the ultra-compact pipe format (``T:k=v;...`` + ``1|name|cat|box``)
    and JSON objects/arrays as automatic fallback.
    """
    text = raw_text.strip()
    # Strip optional markdown code fences
    text = re.sub(r"^```(?:json|text|csv|tsv)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    valid_map = {k.lower(): k for k in valid_box_keys}
    expected_set = set(int(i) for i in expected_ids)

    # 1. Try compact pipe protocol first if the output isn't JSON
    if not text.lstrip().startswith(("{", "[")):
        pipe_out, pipe_themes = _parse_compact_pipe_response(text, valid_map, expected_set)
        if pipe_out:
            return pipe_out, pipe_themes

    parsed_list: list[dict[str, Any]] = []
    raw_themes: dict[str, Any] = {}
    m_obj = re.search(r"\{.*\}", text, flags=re.DOTALL)
    m_arr = re.search(r"\[.*\]", text, flags=re.DOTALL)
    # Prefer full JSON text / outer object first so {"box_themes": ..., "items": [...]} is preserved.
    candidates = [text]
    if m_obj:
        candidates.append(m_obj.group(0))
    if m_arr:
        candidates.append(m_arr.group(0))

    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                if isinstance(obj.get("box_themes"), dict):
                    raw_themes = dict(obj["box_themes"])
                elif isinstance(obj.get("themes"), dict):
                    raw_themes = dict(obj["themes"])
                for key in ("items", "objects", "results", "classifications"):
                    if isinstance(obj.get(key), list):
                        parsed_list = [x for x in obj[key] if isinstance(x, dict)]
                        break
                if parsed_list:
                    break
            elif isinstance(obj, list):
                parsed_list = [x for x in obj if isinstance(x, dict)]
                break
        except json.JSONDecodeError:
            continue

    box_themes: dict[str, str] = {}
    for tk, tv in raw_themes.items():
        bk = _match_box_key(str(tk), valid_map)
        tv_s = str(tv).strip()
        if bk and tv_s:
            box_themes[bk] = tv_s

    out: dict[int, VLMObjectClassification] = {}
    for rec in parsed_list:
        raw_id = rec.get("id", rec.get("index"))
        if raw_id is None:
            continue
        if isinstance(raw_id, str):
            raw_id = raw_id.lstrip("#").strip()
        try:
            idx = int(raw_id)
        except (TypeError, ValueError):
            continue
        if expected_set and idx not in expected_set:
            continue

        name = str(rec.get("name", rec.get("object_name", "object"))).strip() or "object"
        cat = str(rec.get("category", "other")).strip() or "other"
        raw_box = str(rec.get("box", rec.get("target_box", ""))).strip()
        box_key = _match_box_key(raw_box, valid_map)

        try:
            conf = float(rec.get("conf", rec.get("confidence", 0.85)))
        except (TypeError, ValueError):
            conf = 0.85
        conf = float(np.clip(conf, 0.0, 1.0))
        reason = str(rec.get("reason", "")).strip()

        out[idx] = VLMObjectClassification(
            index=idx,
            object_name=name,
            category=cat,
            target_box=box_key,
            confidence=conf,
            reason=reason,
        )

    if not out:
        # Final fallback in case model wrapped compact lines after stray prose
        pipe_out, pipe_themes = _parse_compact_pipe_response(text, valid_map, expected_set)
        if pipe_out:
            return pipe_out, pipe_themes

    return out, box_themes


def parse_vlm_batch_json(
    raw_text: str,
    valid_box_keys: Sequence[str],
    expected_ids: Sequence[int],
) -> dict[int, VLMObjectClassification]:
    """Backwards-compatible wrapper returning only the per-object classification map."""
    out, _ = parse_vlm_batch_response(raw_text, valid_box_keys, expected_ids)
    return out


class QwenVLMRemoteClient:
    """Persistent keep-alive HTTP client for Jetson Thor Qwen3.5-9B service (:8767)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        model_name: str = "Qwen/Qwen3.5-9B",
        timeout_s: float = 90.0,
    ) -> None:
        url = (base_url or DEFAULT_QWEN_SERVER_URL).rstrip("/")
        parsed = urlparse(url)
        if not parsed.hostname:
            raise ValueError(f"Invalid Qwen VLM server URL: {url!r}")
        self.base_url = url
        self.model_name = str(model_name)
        self.host = parsed.hostname
        self.port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        self.is_https = parsed.scheme == "https"
        self.prefix = parsed.path.rstrip("/")
        self.timeout_s = float(timeout_s)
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
                except Exception:
                    pass
                self._conn = None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        full_path = f"{self.prefix}{path}"

        last_err: Exception | None = None
        for _ in range(2):
            with self._lock:
                try:
                    conn = self._get_conn()
                    conn.request(method, full_path, body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(
                            f"Qwen VLM HTTP {resp.status} on {full_path}: "
                            f"{raw.decode('utf-8', 'replace')[:300]}"
                        )
                    return json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    last_err = exc
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
        raise RuntimeError(f"Qwen VLM request failed ({self.base_url}{path}): {last_err}") from last_err

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def classify_and_route_batch(
        self,
        rgb: np.ndarray,
        objects: Sequence[tuple[int, np.ndarray | None, tuple[float, float]]],
        available_boxes: Mapping[str, str],
        *,
        user_instruction: str | None = None,
        box_history: Mapping[str, Sequence[str]] | None = None,
        object_hints: Mapping[int, str] | None = None,
        tile_size: int | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool = False,
    ) -> VLMBatchResult:
        """Classifies all segmented objects in ONE Set-of-Mark VLM call using an ultra-compact
        single-line pipe protocol (~45–60 output tokens instead of ~300 indented JSON tokens).
        """
        if not objects:
            return VLMBatchResult(
                classifications={},
                raw_text="",
                wall_ms=0.0,
                server_timing_ms={},
                box_themes={},
            )

        if tile_size is None:
            n_obj = len(objects)
            eff_tile_size = 224 if n_obj <= 1 else (196 if n_obj <= 3 else 168)
        else:
            eff_tile_size = int(tile_size)
        montage_rgb = build_som_crop_grid(rgb, objects, tile_size=eff_tile_size)
        img_b64 = _encode_rgb_jpeg_b64(montage_rgb, quality=92)
        expected_ids = [int(o[0]) for o in objects]
        box_lines = "\n".join(f"- {k}: {desc}" for k, desc in available_boxes.items())
        valid_keys = list(available_boxes.keys())
        k0 = valid_keys[0]
        k1 = valid_keys[1] if len(valid_keys) > 1 else valid_keys[0]
        theme_example = ";".join(
            f"{k}={'SmallItems' if i == 0 else 'TallContainers'}" for i, k in enumerate(valid_keys)
        )

        hints_block = ""
        if object_hints:
            hint_lines = [
                f"- #{idx}: {object_hints[idx]}"
                for idx in expected_ids
                if idx in object_hints and str(object_hints[idx]).strip()
            ]
            if hint_lines:
                hints_block = (
                    "Measured 3D RGB-D dimensions per tile (use height to distinguish tall standing bottles/containers from flat items or printed graphics):\n"
                    + "\n".join(hint_lines)
                    + "\n"
                )

        history_lines: list[str] = []
        if box_history:
            for bk in valid_keys:
                prev = [str(x).strip() for x in (box_history.get(bk) or ()) if str(x).strip()]
                if prev:
                    history_lines.append(f"- {bk} already holds: {', '.join(prev)}")
        history_block = (
            "Boxes already hold these sorted items (stay semantically consistent):\n"
            + "\n".join(history_lines)
            + "\n"
            if history_lines
            else ""
        )

        if user_instruction and user_instruction.strip():
            routing_rule = f"Follow this user sorting rule strictly: {user_instruction.strip()}\n"
        else:
            routing_rule = (
                "AUTONOMOUS ZERO-PRIOR CLUSTERING (no predefined object types):\n"
                "1. Identify each numbered tile's true object name and semantic category using BOTH its image AND its 3D height/size.\n"
                f"2. Group ALL real physical graspable objects into up to {len(valid_keys)} natural semantic categories "
                "(same category -> SAME box, distinct categories -> DIFFERENT boxes). NEVER put skip on a real physical item (e.g. pen, mouse, tool, bottle, snack) or on a box theme!\n"
                "3. Put taller/bulkier categories in deeper boxes and flatter/smaller categories in shallower boxes.\n"
            )

        prompt = (
            "Robotic tabletop sorting perception. "
            f"Image has {len(objects)} numbered crops ({', '.join(f'#{i}' for i in expected_ids)}), green contours.\n"
            f"{routing_rule}"
            f"Physical boxes:\n{box_lines}\n"
            f"{hints_block}"
            f"{history_block}"
            "Use box=skip ONLY for non-graspable flat printed QR codes, mousepad text/logos, shadows, desk grommets, or robot parts.\n"
            "Reply ONLY with plain-text lines (4 pipe-separated fields per item, NO JSON, NO markdown fences, NO prose).\n"
            "Example format:\n"
            f"T:{theme_example}\n"
            f"1|marker|stationery|{k0}\n"
            f"2|bottle|beverage|{k1}\n"
            "3|qr_code|background|skip\n"
            "Now classify the actual tiles in the image:"
        )

        eff_max_tokens = int(max_tokens) if max_tokens is not None else max(96, 32 + 24 * len(objects))
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": eff_max_tokens,
            "temperature": 0.0,
            "enable_thinking": bool(enable_thinking),
        }

        t0 = time.perf_counter()
        raw = self._request_json("POST", "/v1/chat/completions", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        content = str(raw["choices"][0]["message"]["content"])
        server_timing = {str(k): float(v) for k, v in (raw.get("timing") or {}).items()}
        parsed, themes = parse_vlm_batch_response(content, valid_keys, expected_ids)
        return VLMBatchResult(
            classifications=parsed,
            raw_text=content,
            wall_ms=round(wall_ms, 2),
            server_timing_ms=server_timing,
            som_montage_rgb=montage_rgb,
            box_themes=themes,
        )
