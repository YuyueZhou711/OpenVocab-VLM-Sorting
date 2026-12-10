"""Background change-triggered SAM 3 + Qwen3.5-9B scene analyzer for zero-wait sorting.

Decouples slow open-vocabulary semantic reasoning (Qwen3.5-9B, ~2.5-5.5 s) from
real-time robot pick-and-place execution (~8.5 s per cycle):

  1. ``SharedWorldState`` maintains thread-safe known boxes, ready-to-pick items
     (with their source RGB-D frames and masks for Express-mode GraspGen),
     box semantic history/themes, and an evictable XY semantic cache protected by
     picked-zone temporal watermarks (preventing stale in-flight background frames
     from resurrecting already-picked objects).
  2. ``NovelForegroundTracker`` (Level 1, ~2 Hz CPU, <10 ms) masks out the live
     moving robot arm (FK projection of ``q_before | q_after``), stationary boxes,
     the active pick zone, known queued items, and confirmed skip artifacts. It
     filters out hovering human hands (height > 23 cm or border-touching arms)
     and only triggers Level 2 once a new tabletop blob settles for >= 0.35 s.
  3. ``BackgroundSceneAnalyzer`` (Level 2, async thread) runs incremental SAM 3 +
     Qwen3.5-9B using dedicated HTTP clients on ONLY newly discovered uncached
     objects, pushing classified targets into ``SharedWorldState.ready_items``
     while the robot arm is busy moving.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import cv2
import numpy as np

from conveyor_sorting.perception.graspgen_client import GraspGenRemoteClient
from conveyor_sorting.perception.qwen_vlm_client import QwenVLMRemoteClient
from conveyor_sorting.perception.sam3_client import SAM3RemoteClient
from litearm_sim2real.config_cal import CameraCalibration
from litearm_sim2real.pick_place_box import (
    DEFAULT_SORTING_ROI_BASE_XY,
    DetectedBox,
    DetectedItem,
    classify_items_with_qwen,
    detect_items_and_boxes_rgbd_with_stats,
    enrich_item_with_graspgen,
)
from litearm_sim2real.safety import LiteArmSafetyAndIk


@dataclass
class QueuedSceneItem:
    """A semantically routed tabletop object ready for Express-mode GraspGen + pick."""

    item: DetectedItem
    rgb: np.ndarray
    depth_m: np.ndarray
    captured_at: float
    source_tag: str = "initial"


@dataclass(frozen=True)
class BackgroundAnalysisEvent:
    """Structured timing & outcome record for one background Level-2 analysis run."""

    seq: int
    tag: str
    started_at_rel_s: float
    sam3_wall_s: float
    qwen_wall_s: float
    new_items_added: int
    labels: tuple[str, ...]
    som_path: str = ""
    error: str = ""
    finished_at_rel_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "tag": str(self.tag),
            "started_at_rel_s": round(float(self.started_at_rel_s), 3),
            "sam3_wall_s": round(float(self.sam3_wall_s), 4),
            "qwen_wall_s": round(float(self.qwen_wall_s), 4),
            "new_items_added": int(self.new_items_added),
            "labels": list(self.labels),
            "som_path": str(self.som_path),
            "error": str(self.error),
            "finished_at_rel_s": round(float(self.finished_at_rel_s), 3),
        }


@dataclass(frozen=True)
class Level1Decision:
    """Result of one fast CPU Level-1 foreground & stability check."""

    status: str  # "idle" | "human_intrusion" | "border_intrusion" | "settling" | "trigger"
    blob_centroids_xy: tuple[tuple[float, float], ...] = ()
    cand_area_ds: int = 0
    stable_streak: int = 0
    detail: str = ""


def _inside_any_box(
    cx: float,
    cy: float,
    boxes: Mapping[str, DetectedBox],
    scale: float = 0.54,
    *,
    item: DetectedItem | None = None,
) -> bool:
    for bx in boxes.values():
        if bx.mask_bool is not None and item is not None:
            bh, bw = bx.mask_bool.shape[:2]
            if item.mask_bool is not None and item.mask_bool.shape == (bh, bw):
                area = max(1, int(np.count_nonzero(item.mask_bool)))
                if int(np.count_nonzero(item.mask_bool & bx.mask_bool)) >= int(0.40 * area):
                    return True
                continue
            u = int(np.clip(round(item.centroid_uv[0]), 0, bw - 1))
            v = int(np.clip(round(item.centroid_uv[1]), 0, bh - 1))
            if bool(bx.mask_bool[v, u]):
                return True
            continue
        if (
            abs(cx - float(bx.center_base[0])) < scale * float(bx.span_xy_m[0])
            and abs(cy - float(bx.center_base[1])) < scale * float(bx.span_xy_m[1])
        ):
            return True
    return False


class SharedWorldState:
    """Thread-safe shared world model between the main motion loop and background analyzer."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self.known_boxes: dict[str, DetectedBox] = {}
        self.semantic_cache: list[dict[str, Any]] = []
        self.box_history: dict[str, list[str]] = {}
        self.box_themes: dict[str, str] = {}
        self.ready_items: list[QueuedSceneItem] = []
        self.active_pick_xy: tuple[float, float] | None = None
        # (pick_xy, completed_monotonic_ts): frames captured <= completed_ts cannot resurrect pick_xy.
        self.picked_zones: list[tuple[tuple[float, float], float]] = []
        self.bg_events: list[BackgroundAnalysisEvent] = []

    def merge_boxes(self, det_boxes: Mapping[str, DetectedBox]) -> dict[str, DetectedBox]:
        with self._lock:
            self.known_boxes.update(det_boxes)
            return dict(self.known_boxes)

    def snapshot_cache_context(
        self,
    ) -> tuple[
        list[dict[str, Any]],
        dict[str, list[str]],
        dict[str, str],
        dict[str, DetectedBox],
    ]:
        """Returns isolated copies so VLM calls can run outside the lock without data races."""
        with self._lock:
            cache_copy = [dict(e) for e in self.semantic_cache]
            hist_copy = {k: list(v) for k, v in self.box_history.items()}
            themes_copy = dict(self.box_themes)
            boxes_copy = dict(self.known_boxes)
            return cache_copy, hist_copy, themes_copy, boxes_copy

    def snapshot_level1_exclusions(
        self,
    ) -> tuple[
        dict[str, DetectedBox],
        tuple[float, float] | None,
        list[DetectedItem],
        list[tuple[float, float]],
    ]:
        """Returns lightweight immutable/shallow copies needed by Level-1 CPU masking."""
        with self._lock:
            boxes = dict(self.known_boxes)
            active_xy = self.active_pick_xy
            ready = [q.item for q in self.ready_items]
            skip_xys = [
                (float(e["xy"][0]), float(e["xy"][1]))
                for e in self.semantic_cache
                if not str(e.get("target_box", "")).strip()
            ]
            return boxes, active_xy, ready, skip_xys

    def get_ready_items_snapshot(self) -> tuple[list[QueuedSceneItem], dict[str, DetectedBox]]:
        with self._lock:
            return list(self.ready_items), dict(self.known_boxes)

    def ready_count(self) -> int:
        with self._lock:
            return len(self.ready_items)

    def is_robot_busy(self) -> bool:
        """Returns True if an active pick is in progress or queued items are already waiting."""
        with self._lock:
            return self.active_pick_xy is not None or len(self.ready_items) > 0

    def set_active_pick(self, xy: tuple[float, float] | None) -> None:
        with self._lock:
            self.active_pick_xy = None if xy is None else (float(xy[0]), float(xy[1]))

    def is_stale_for_picked_zone(
        self,
        xy: tuple[float, float],
        frame_ts: float,
        *,
        picked_radius_m: float = 0.065,
        active_radius_m: float = 0.070,
    ) -> bool:
        """Returns True if ``xy`` matches the active pick or a zone picked AFTER ``frame_ts``."""
        with self._lock:
            cx, cy = float(xy[0]), float(xy[1])
            if self.active_pick_xy is not None:
                if float(np.hypot(cx - self.active_pick_xy[0], cy - self.active_pick_xy[1])) < active_radius_m:
                    return True
            for pxy, done_ts in self.picked_zones:
                if frame_ts <= done_ts and float(np.hypot(cx - pxy[0], cy - pxy[1])) < picked_radius_m:
                    return True
            return False

    def seed_from_scan(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        items: Sequence[DetectedItem],
        boxes: Mapping[str, DetectedBox],
        *,
        captured_at: float | None = None,
        tag: str = "initial",
        new_cache_entries: Sequence[Mapping[str, Any]] | None = None,
        new_box_history: Mapping[str, Sequence[str]] | None = None,
        new_box_themes: Mapping[str, str] | None = None,
    ) -> list[QueuedSceneItem]:
        """Replaces ready_items from an unobstructed main-thread scan and merges metadata."""
        ts = float(time.monotonic() if captured_at is None else captured_at)
        with self._lock:
            self.known_boxes.update(boxes)
            if new_box_themes:
                self.box_themes.update({str(k): str(v) for k, v in new_box_themes.items() if v})
            if new_box_history:
                for bk, tags in new_box_history.items():
                    hist = self.box_history.setdefault(str(bk), [])
                    for t in tags:
                        if t not in hist:
                            hist.append(str(t))
            if new_cache_entries:
                self._merge_cache_entries_locked(new_cache_entries, frame_ts=ts, check_stale=False)

            seeded: list[QueuedSceneItem] = []
            for it in items:
                cx, cy = float(it.center_base[0]), float(it.center_base[1])
                if _inside_any_box(cx, cy, self.known_boxes, item=it):
                    continue
                if self.active_pick_xy is not None:
                    if float(np.hypot(cx - self.active_pick_xy[0], cy - self.active_pick_xy[1])) < 0.065:
                        continue
                seeded.append(
                    QueuedSceneItem(
                        item=it,
                        rgb=rgb,
                        depth_m=depth_m,
                        captured_at=ts,
                        source_tag=tag,
                    )
                )
            self.ready_items = seeded
            self._cond.notify_all()
            return list(self.ready_items)

    def mark_item_picked(
        self,
        xy: tuple[float, float],
        *,
        now_ts: float | None = None,
        evict_cache_radius_m: float = 0.055,
        queue_radius_m: float = 0.060,
        keep_semantic_cache: bool = False,
        clear_active: bool = True,
    ) -> int:
        """Removes a picked item from the queue, evicts its XY semantic cache, and records watermark.

        Preserves ``box_history`` and ``box_themes`` so subsequent new items placed into
        the freed spot are re-classified by Qwen3.5-9B with consistent box semantics.
        """
        ts = float(time.monotonic() if now_ts is None else now_ts)
        px, py = float(xy[0]), float(xy[1])
        with self._lock:
            self.ready_items = [
                q
                for q in self.ready_items
                if float(np.hypot(float(q.item.center_base[0]) - px, float(q.item.center_base[1]) - py))
                >= queue_radius_m
            ]
            evicted = 0
            if not keep_semantic_cache:
                kept_cache: list[dict[str, Any]] = []
                for entry in self.semantic_cache:
                    ex, ey = float(entry["xy"][0]), float(entry["xy"][1])
                    if float(np.hypot(ex - px, ey - py)) < evict_cache_radius_m:
                        evicted += 1
                    else:
                        kept_cache.append(entry)
                self.semantic_cache = kept_cache

            self.picked_zones = [
                (zxy, zts) for (zxy, zts) in self.picked_zones if (ts - zts) <= 60.0
            ]
            self.picked_zones.append(((px, py), ts))
            if clear_active:
                self.active_pick_xy = None
            self._cond.notify_all()
            return evicted

    def _merge_cache_entries_locked(
        self,
        entries: Sequence[Mapping[str, Any]],
        *,
        frame_ts: float,
        check_stale: bool = True,
        dedup_radius_m: float = 0.032,
    ) -> int:
        added_n = 0
        for raw in entries:
            xy = (float(raw["xy"][0]), float(raw["xy"][1]))
            if check_stale and self.is_stale_for_picked_zone(xy, frame_ts):
                continue
            matched_idx = None
            best_d = dedup_radius_m
            for idx, existing in enumerate(self.semantic_cache):
                d = float(np.hypot(xy[0] - existing["xy"][0], xy[1] - existing["xy"][1]))
                if d < best_d:
                    matched_idx, best_d = idx, d
            dimensions = raw.get("dimensions_m")
            if matched_idx is not None and dimensions is None:
                continue
            entry = {
                "xy": xy,
                "label": str(raw.get("label", "")),
                "category": str(raw.get("category", "")),
                "target_box": str(raw.get("target_box", "")),
                "confidence": float(raw.get("confidence", 0.0)),
            }
            if dimensions is not None:
                entry["dimensions_m"] = tuple(float(value) for value in dimensions)
            if matched_idx is None:
                self.semantic_cache.append(entry)
                added_n += 1
            elif entry != self.semantic_cache[matched_idx]:
                self.semantic_cache[matched_idx] = entry
                added_n += 1
        return added_n

    def ingest_background_items(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        items: Sequence[DetectedItem],
        boxes: Mapping[str, DetectedBox],
        *,
        frame_ts: float,
        tag: str,
        new_cache_entries: Sequence[Mapping[str, Any]] = (),
        new_box_history: Mapping[str, Sequence[str]] | None = None,
        new_box_themes: Mapping[str, str] | None = None,
        match_radius_m: float = 0.055,
    ) -> tuple[list[DetectedItem], int]:
        """Atomically merges background SAM 3 + Qwen results while guarding against stale frames.

        Returns ``(newly_added_items, new_cache_entries_merged)``.
        """
        with self._lock:
            self.known_boxes.update(boxes)
            if new_box_themes:
                for bk, theme in new_box_themes.items():
                    if bk not in self.box_themes and str(theme).strip():
                        self.box_themes[str(bk)] = str(theme).strip()
            if new_box_history:
                for bk, tags in new_box_history.items():
                    hist = self.box_history.setdefault(str(bk), [])
                    for t in tags:
                        ts_s = str(t).strip()
                        if ts_s and ts_s not in hist:
                            hist.append(ts_s)

            cache_added = self._merge_cache_entries_locked(
                new_cache_entries, frame_ts=frame_ts, check_stale=True
            )

            newly_added: list[DetectedItem] = []
            for it in items:
                if not it.target_box_key:
                    continue
                cx, cy = float(it.center_base[0]), float(it.center_base[1])
                if _inside_any_box(cx, cy, self.known_boxes, item=it):
                    continue
                if self.is_stale_for_picked_zone((cx, cy), frame_ts):
                    continue

                matched_idx: int | None = None
                best_d = float(match_radius_m)
                for idx, existing in enumerate(self.ready_items):
                    ex, ey = float(existing.item.center_base[0]), float(existing.item.center_base[1])
                    d = float(np.hypot(cx - ex, cy - ey))
                    if d < best_d:
                        best_d = d
                        matched_idx = idx

                if matched_idx is not None:
                    if frame_ts > self.ready_items[matched_idx].captured_at:
                        self.ready_items[matched_idx] = QueuedSceneItem(
                            item=it,
                            rgb=rgb,
                            depth_m=depth_m,
                            captured_at=frame_ts,
                            source_tag=tag,
                        )
                else:
                    self.ready_items.append(
                        QueuedSceneItem(
                            item=it,
                            rgb=rgb,
                            depth_m=depth_m,
                            captured_at=frame_ts,
                            source_tag=tag,
                        )
                    )
                    newly_added.append(it)

            if newly_added or cache_added:
                self._cond.notify_all()
            return newly_added, cache_added

    def record_bg_event(self, event: BackgroundAnalysisEvent) -> None:
        with self._lock:
            self.bg_events.append(event)
            self._cond.notify_all()

    def find_next_unenriched_item(self) -> tuple[tuple[float, float], DetectedItem, np.ndarray, float] | None:
        """Returns the first queued item lacking GraspGen candidates (excluding active pick)."""
        with self._lock:
            for q in self.ready_items:
                if q.item.graspgen_candidates or q.item.grasp_source != "pca":
                    continue
                if q.item.mask_bool is None:
                    continue
                xy = (float(q.item.center_base[0]), float(q.item.center_base[1]))
                if self.active_pick_xy is not None:
                    if float(np.hypot(xy[0] - self.active_pick_xy[0], xy[1] - self.active_pick_xy[1])) < 0.065:
                        continue
                return xy, q.item, q.depth_m, q.captured_at
            return None

    def update_item_graspgen(
        self,
        xy: tuple[float, float],
        expected_captured_at: float,
        enriched_item: DetectedItem,
    ) -> bool:
        """Attaches background-computed GraspGen candidates back to the matching queued item."""
        with self._lock:
            for q in self.ready_items:
                qx, qy = float(q.item.center_base[0]), float(q.item.center_base[1])
                if (
                    abs(q.captured_at - expected_captured_at) < 1e-6
                    and float(np.hypot(qx - xy[0], qy - xy[1])) < 0.020
                ):
                    q.item = enriched_item
                    return True
            return False

    def wait_for_ready_or_timeout(self, timeout_s: float) -> bool:
        """Waits until ``ready_items`` is non-empty or ``timeout_s`` elapses."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while not self.ready_items:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def notify_all(self) -> None:
        with self._cond:
            self._cond.notify_all()


class NovelForegroundTracker:
    """Fast CPU Level-1 change, human-hand intrusion, and settling detector (~2 Hz, <10 ms)."""

    def __init__(
        self,
        cal: CameraCalibration,
        *,
        fixed_table_z_m: float | None = -0.0085,
        roi_base_xy: tuple[float, float, float, float] = DEFAULT_SORTING_ROI_BASE_XY,
        stride: int = 3,
        min_elev_m: float = 0.006,
        max_item_height_m: float = 0.22,
        human_height_m: float = 0.23,
        min_blob_area_full_px: int = 220,
        max_blob_area_full_px: int = 48000,
        chroma_diff_thresh: float = 18.0,
        min_stable_frames: int = 2,
        min_stable_s: float = 0.35,
        stable_iou_thresh: float = 0.50,
        stable_centroid_max_m: float = 0.018,
        stable_rgb_motion_max: float = 15.0,
        max_unstable_streak: int = 6,
        static_border_grace_s: float = 1.5,
        shallow_border_px: float = 48.0,
        cooldown_s: float = 3.0,
    ) -> None:
        self.cal = cal
        self.fixed_table_z_m = fixed_table_z_m
        self.roi_base_xy = roi_base_xy
        self.stride = max(1, int(stride))
        self.min_elev_m = float(min_elev_m)
        self.max_item_height_m = float(max_item_height_m)
        self.human_height_m = float(human_height_m)
        self.min_blob_area_ds = max(16, int(round(min_blob_area_full_px / (self.stride * self.stride))))
        self.max_blob_area_ds = max(
            self.min_blob_area_ds * 4, int(round(max_blob_area_full_px / (self.stride * self.stride)))
        )
        self.chroma_diff_thresh = float(chroma_diff_thresh)
        self.min_stable_frames = max(1, int(min_stable_frames))
        self.min_stable_s = max(0.0, float(min_stable_s))
        self.stable_iou_thresh = float(stable_iou_thresh)
        self.stable_centroid_max_m = float(stable_centroid_max_m)
        self.stable_rgb_motion_max = float(stable_rgb_motion_max)
        self.max_unstable_streak = max(2, int(max_unstable_streak))
        self.static_border_grace_s = max(0.0, float(static_border_grace_s))
        self.shallow_border_px = max(0.0, float(shallow_border_px))
        self.cooldown_s = float(cooldown_s)

        self._grid_shape: tuple[int, int] | None = None
        self._u_grid: np.ndarray | None = None
        self._v_grid: np.ndarray | None = None
        self._table_plane_cache: tuple[int, int, int, float, np.ndarray] | None = None
        self._ref_ab: np.ndarray | None = None
        self._ref_valid: np.ndarray | None = None

        self._prev_cand_mask: np.ndarray | None = None
        self._prev_centroids_xy: tuple[tuple[float, float], ...] = ()
        self._prev_robot_mask_ds: np.ndarray | None = None
        self._prev_rgb_ds: np.ndarray | None = None
        self._prev_frame_rgb_ds: np.ndarray | None = None
        self._prev_frame_ab_ds: np.ndarray | None = None
        self._prev_border_robot_excl: np.ndarray | None = None
        self._stable_streak: int = 0
        self._unstable_streak: int = 0
        self._stable_since_ts: float = 0.0
        self._static_border_mask: np.ndarray | None = None
        self._static_border_since_ts: float | None = None
        self._static_border_miss_streak = 0
        self._ignored_border_mask: np.ndarray | None = None
        self._ignored_border_misses: np.ndarray | None = None
        self._init_static_border_excl: np.ndarray | None = None
        self._init_static_border_ab: np.ndarray | None = None
        # Cooldown for blobs where Level-2 SAM3 returned 0 detections (prevents noise spin)
        self._cooldown_blobs: list[tuple[tuple[float, float], float]] = []

    def reset_stability(self) -> None:
        self._prev_cand_mask = None
        self._prev_centroids_xy = ()
        self._prev_robot_mask_ds = None
        self._prev_rgb_ds = None
        self._stable_streak = 0
        self._unstable_streak = 0
        self._stable_since_ts = 0.0

    def add_blob_cooldown(self, centroids_xy: Sequence[tuple[float, float]], now_ts: float | None = None) -> None:
        ts = float(time.monotonic() if now_ts is None else now_ts)
        exp = ts + self.cooldown_s
        self._cooldown_blobs = [(xy, t) for (xy, t) in self._cooldown_blobs if t > ts]
        for xy in centroids_xy:
            self._cooldown_blobs.append(((float(xy[0]), float(xy[1])), exp))

    def _ensure_grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid_shape != (h, w):
            us = np.arange(0, w, self.stride, dtype=np.float64)
            vs = np.arange(0, h, self.stride, dtype=np.float64)
            self._u_grid, self._v_grid = np.meshgrid(us, vs)
            self._grid_shape = (h, w)
            ds_h, ds_w = self._u_grid.shape
            self._ref_ab = np.zeros((ds_h, ds_w, 2), dtype=np.float32)
            self._ref_valid = np.zeros((ds_h, ds_w), dtype=bool)
            self._static_border_mask = None
            self._static_border_since_ts = None
            self._static_border_miss_streak = 0
            self._ignored_border_mask = None
            self._ignored_border_misses = None
            self._init_static_border_excl = None
            self._init_static_border_ab = None
            self._prev_frame_rgb_ds = None
            self._prev_frame_ab_ds = None
            self._prev_border_robot_excl = None
            self.reset_stability()
        assert self._u_grid is not None and self._v_grid is not None
        return self._u_grid, self._v_grid

    def _update_chroma_reference(
        self, update_mask: np.ndarray, ab: np.ndarray, chroma_diff: np.ndarray
    ) -> None:
        """Learns flat tabletop colors and tracks small lighting drifts."""
        assert self._ref_ab is not None and self._ref_valid is not None
        init_mask = update_mask & ~self._ref_valid
        ema_mask = update_mask & self._ref_valid & (chroma_diff < 12.0)
        self._ref_ab[init_mask] = ab[init_mask]
        self._ref_valid[init_mask] = True
        self._ref_ab[ema_mask] = 0.95 * self._ref_ab[ema_mask] + 0.05 * ab[ema_mask]

    @staticmethod
    def _border_components(stats: np.ndarray, shape: tuple[int, int], margin: int) -> np.ndarray:
        ds_h, ds_w = shape
        left, top, width, height, _ = stats.T
        at_border = (
            (left <= margin) | (top <= margin)
            | (left + width >= ds_w - margin) | (top + height >= ds_h - margin)
        )
        at_border[0] = False
        return at_border

    def _check_border(
        self,
        labels: np.ndarray,
        stats: np.ndarray,
        check_border: np.ndarray,
        valid: np.ndarray,
        height_map: np.ndarray,
        rgb_ds: np.ndarray,
        ab: np.ndarray,
        *,
        robot_border_excl: np.ndarray | None,
        initial_border_still: np.ndarray | None,
        margin: int,
        area_thresh: int,
        ts: float,
        arm_moving: bool,
    ) -> str:
        ds_h, ds_w = labels.shape
        kernel = np.ones((3, 3), dtype=np.uint8)
        if robot_border_excl is not None and np.any(check_border):
            unobscured = check_border[labels] & ~robot_border_excl
            _, labels, stats, _ = cv2.connectedComponentsWithStats(unobscured.astype(np.uint8))
            check_border = self._border_components(stats, labels.shape, margin)
            check_border &= stats[:, cv2.CC_STAT_AREA] >= area_thresh

        mid_border_mask = np.zeros(labels.shape, dtype=bool)
        ignored_seen = np.zeros(labels.shape, dtype=bool)
        ignored_moved = np.zeros(labels.shape, dtype=bool)
        shallow_border_ds = max(margin + 1, int(round(self.shallow_border_px / self.stride)))
        moving_detail = tall_detail = grace_detail = ""
        for idx in np.flatnonzero(check_border):
            comp_b = labels == idx
            x, y, w, h, area = (int(value) for value in stats[idx])
            edge_names: list[str] = []
            inward_reaches: list[int] = []
            for edge_name, touches, reach in (
                ("top", y <= margin, y + h),
                ("bottom", y + h >= ds_h - margin, ds_h - y),
                ("left", x <= margin, x + w),
                ("right", x + w >= ds_w - margin, ds_w - x),
            ):
                if touches:
                    edge_names.append(edge_name)
                    inward_reaches.append(reach)
            edge = "+".join(edge_names)
            inward_ds = min(inward_reaches) if inward_reaches else min(w, h)
            is_shallow = inward_ds <= shallow_border_ds

            motion_pixels = comp_b
            if self._prev_border_robot_excl is not None:
                # Newly uncovered robot pixels have no reliable previous appearance.
                motion_pixels = comp_b & ~self._prev_border_robot_excl
            mean_ab_diff = mean_rgb_diff = mean_rgb_diff_zm = 0.0
            if (
                self._prev_frame_ab_ds is not None
                and self._prev_frame_rgb_ds is not None
                and np.any(motion_pixels)
            ):
                ab_diff = np.abs(ab[motion_pixels] - self._prev_frame_ab_ds[motion_pixels])
                mean_ab_diff = float(ab_diff.sum(axis=1).mean())
                cur = rgb_ds[motion_pixels].astype(np.float32)
                prev = self._prev_frame_rgb_ds[motion_pixels].astype(np.float32)
                mean_rgb_diff = float(np.mean(np.abs(cur - prev)))
                diff_zm = (cur - cur.mean(axis=0)) - (prev - prev.mean(axis=0))
                mean_rgb_diff_zm = float(np.mean(np.abs(diff_zm)))
            raw_moving = mean_ab_diff >= 10.0 or (mean_rgb_diff >= 15.0 and mean_rgb_diff_zm >= 10.0)

            valid_b = comp_b & valid
            valid_cnt = int(np.count_nonzero(valid_b))
            valid_ratio = valid_cnt / max(1, area)
            min_valid_b = max(25, int(round(0.35 * area)))
            h50 = p75_h = p90_h = 0.0
            if valid_cnt >= min_valid_b:
                h50, p75_h, p90_h = np.percentile(height_map[valid_b], (50, 75, 90))

            # Flat shadows or exposure flicker strictly within the outer shallow border strip
            # lack 3D elevation and inward reach, so ignore them locally without aborting tabletop.
            border_moving = raw_moving and (not is_shallow or p75_h >= 0.05)

            if self._ignored_border_mask is not None:
                overlap = np.count_nonzero(comp_b & self._ignored_border_mask)
                if border_moving and overlap:
                    ignored_moved |= comp_b
                elif overlap / area >= 0.70:
                    ignored_seen |= comp_b
                    continue
            if (
                not border_moving
                and initial_border_still is not None
                and np.count_nonzero(comp_b & initial_border_still) / area >= 0.70
            ):
                continue

            metrics = (
                f"bbox=({x},{y},{w},{h}) area_ds={area} valid={valid_cnt}/{area} "
                f"valid_ratio={valid_ratio:.2f} h50={h50:.3f} p75={p75_h:.3f} p90={p90_h:.3f} "
                f"ab_diff={mean_ab_diff:.1f} rgb_zm={mean_rgb_diff_zm:.1f}"
            )
            if border_moving:
                moving_detail = moving_detail or f"edge={edge} reason=moving {metrics}"
            elif p75_h >= 0.16:
                if is_shallow:
                    # Tall static lip hugging only the shallow border band: grace -> auto-ignore
                    # rather than deadlocking the entire workspace permanently.
                    mid_border_mask |= comp_b
                    grace_detail = grace_detail or f"edge={edge} reason=grace {metrics}"
                else:
                    tall_detail = tall_detail or f"edge={edge} reason=tall {metrics}"
            elif p75_h >= 0.06 and not is_shallow:
                mid_border_mask |= comp_b
                grace_detail = grace_detail or f"edge={edge} reason=grace {metrics}"

        # Expire missing regions independently and preserve them through robot occlusion.
        if self._ignored_border_mask is not None and not arm_moving:
            assert self._ignored_border_misses is not None
            if np.any(ignored_moved):
                _, regions = cv2.connectedComponents(self._ignored_border_mask.astype(np.uint8))
                moved_ids = np.unique(regions[ignored_moved & self._ignored_border_mask])
                self._ignored_border_mask &= ~np.isin(regions, moved_ids)
            seen = cv2.dilate(ignored_seen.astype(np.uint8), kernel) > 0
            self._ignored_border_misses[self._ignored_border_mask & ~seen] += 1
            self._ignored_border_misses[seen] = 0
            self._ignored_border_mask &= self._ignored_border_misses <= 2
            if not np.any(self._ignored_border_mask):
                self._ignored_border_mask = None
                self._ignored_border_misses = None

        if moving_detail and not arm_moving:
            self._static_border_mask = None
            self._static_border_since_ts = None
            self._static_border_miss_streak = 0

        # A brief loss of stereo support or a fragmented rim keeps its original grace timer.
        same_static_border = False
        if self._static_border_mask is not None:
            intersect = np.count_nonzero(mid_border_mask & self._static_border_mask)
            union = np.count_nonzero(mid_border_mask | self._static_border_mask)
            same_static_border = intersect / max(1, union) >= 0.50
            if same_static_border:
                self._static_border_miss_streak = 0
            elif not arm_moving:
                self._static_border_miss_streak += 1
                if self._static_border_miss_streak > 2:
                    self._static_border_mask = None
                    self._static_border_since_ts = None
                    self._static_border_miss_streak = 0

        if grace_detail:
            if self._static_border_mask is None:
                self._static_border_since_ts = ts
                same_static_border = True
            if same_static_border:
                assert self._static_border_since_ts is not None
                self._static_border_mask = mid_border_mask
                if ts - self._static_border_since_ts >= self.static_border_grace_s:
                    promoted = cv2.dilate(mid_border_mask.astype(np.uint8), kernel) > 0
                    if self._ignored_border_mask is None:
                        self._ignored_border_mask = promoted
                        self._ignored_border_misses = np.zeros(labels.shape, dtype=np.uint8)
                    else:
                        assert self._ignored_border_misses is not None
                        self._ignored_border_mask |= promoted
                        self._ignored_border_misses[promoted] = 0
                    self._static_border_mask = None
                    self._static_border_since_ts = None
                    grace_detail = ""

        return moving_detail or tall_detail or grace_detail

    def update(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        robot_mask: np.ndarray | None,
        *,
        known_boxes: Mapping[str, DetectedBox],
        active_pick_xy: tuple[float, float] | None,
        ready_items: Sequence[DetectedItem],
        skip_xys: Sequence[tuple[float, float]] = (),
        now_ts: float | None = None,
        arm_moving: bool = False,
    ) -> Level1Decision:
        """Evaluates one RGB-D frame and returns whether a new settled item should trigger Level 2."""
        return self._evaluate_frame(
            rgb, depth_m, robot_mask, known_boxes=known_boxes, active_pick_xy=active_pick_xy,
            ready_items=ready_items, skip_xys=skip_xys, now_ts=now_ts, arm_moving=arm_moving,
        )

    def lock_initial_static_border(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        robot_mask: np.ndarray | None,
        *,
        known_boxes: Mapping[str, DetectedBox],
        known_items: Sequence[DetectedItem],
    ) -> None:
        """Records border fixtures and the tabletop reference from the unobstructed startup scan."""
        self._evaluate_frame(
            rgb, depth_m, robot_mask, known_boxes=known_boxes, ready_items=known_items,
            lock_initial_border=True,
        )

    def _evaluate_frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        robot_mask: np.ndarray | None,
        *,
        known_boxes: Mapping[str, DetectedBox],
        ready_items: Sequence[DetectedItem],
        active_pick_xy: tuple[float, float] | None = None,
        skip_xys: Sequence[tuple[float, float]] = (),
        now_ts: float | None = None,
        arm_moving: bool = False,
        lock_initial_border: bool = False,
    ) -> Level1Decision:
        ts = float(time.monotonic() if now_ts is None else now_ts)
        h, w = depth_m.shape[:2]
        s = self.stride
        u_grid, v_grid = self._ensure_grid(h, w)
        ds_h, ds_w = u_grid.shape

        dep_ds = depth_m[::s, ::s]
        rgb_ds = rgb[::s, ::s]
        ab = cv2.cvtColor(rgb_ds, cv2.COLOR_RGB2LAB)[..., 1:3].astype(np.float32)
        if robot_mask is not None and robot_mask.shape == (h, w):
            rob_ds = robot_mask[::s, ::s]
        else:
            rob_ds = np.zeros((ds_h, ds_w), dtype=bool)
        robot_border_excl = None
        if arm_moving and np.any(rob_ds):
            radius = max(1, round(18 / s))
            pad = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
            robot_border_excl = cv2.dilate(rob_ds.astype(np.uint8), pad) > 0

        valid = np.isfinite(dep_ds) & (dep_ds >= 0.20) & (dep_ds <= 1.25) & (~rob_ds)
        if hasattr(self.cal, "project_depth_grid_to_base"):
            dep_safe = np.where(valid, dep_ds, 0.0)
            p0_f32, ray_f32 = self.cal.get_base_ray_lut(h, w, stride=s, dtype=np.float32)
            z_cam = dep_safe.astype(np.float32, copy=False) + np.float32(self.cal.depth_z_bias_m)
            pts = p0_f32 + ray_f32 * z_cam[..., None]
            pts[~valid] = 0.0
        else:
            pts = np.zeros((ds_h, ds_w, 3), dtype=np.float32)
            if np.any(valid):
                pts[valid] = self.cal.pixel_depth_to_base(
                    u_grid[valid], v_grid[valid], dep_ds[valid]
                ).astype(np.float32)

        x_lo, x_hi, y_lo, y_hi = self.roi_base_xy
        in_roi = (
            valid
            & (pts[..., 0] >= x_lo)
            & (pts[..., 0] <= x_hi)
            & (pts[..., 1] >= y_lo)
            & (pts[..., 1] <= y_hi)
            & ~((pts[..., 0] > -0.11) & (pts[..., 0] < 0.12) & (pts[..., 1] < 0.10))
            & ~((pts[..., 0] > 0.02) & (pts[..., 1] < 0.14))
        )
        if int(np.count_nonzero(in_roi)) < 120:
            self._prev_frame_rgb_ds = rgb_ds.copy()
            self._prev_frame_ab_ds = ab
            self._prev_border_robot_excl = robot_border_excl
            self.reset_stability()
            return Level1Decision(status="idle")

        if self.fixed_table_z_m is not None:
            z_table = float(self.fixed_table_z_m)
        else:
            z_table = float(np.percentile(pts[in_roi, 2], 15))
        height_map = pts[..., 2] - z_table

        # Table-plane projected XY fallback for invalid-depth pixels (e.g. stereo depth dropouts
        # on translucent/glossy plastic boxes) so Lab chroma tracking stays hole-free and stable.
        pts_chroma = pts
        in_chroma_roi = in_roi
        invalid_unmasked = (~valid) & (~rob_ds)
        if np.any(invalid_unmasked) and hasattr(self.cal, "get_base_ray_lut"):
            z_q = round(z_table, 4)
            if (
                self._table_plane_cache is None
                or self._table_plane_cache[:4] != (h, w, s, z_q)
            ):
                p0_f32, ray_f32 = self.cal.get_base_ray_lut(h, w, stride=s, dtype=np.float32)
                rz = ray_f32[..., 2]
                t_plane = np.where(
                    np.abs(rz) > np.float32(1e-5),
                    (np.float32(z_table) - p0_f32[2]) / np.where(np.abs(rz) > np.float32(1e-5), rz, np.float32(-1.0)),
                    np.float32(0.0),
                )
                plane_pts = p0_f32 + ray_f32 * t_plane[..., None]
                self._table_plane_cache = (h, w, s, z_q, plane_pts)
            plane_pts = self._table_plane_cache[4]
            pts_chroma = np.where(valid[..., None], pts, plane_pts)
            in_chroma_roi = (
                (~rob_ds)
                & (pts_chroma[..., 0] >= x_lo)
                & (pts_chroma[..., 0] <= x_hi)
                & (pts_chroma[..., 1] >= y_lo)
                & (pts_chroma[..., 1] <= y_hi)
                & ~((pts_chroma[..., 0] > -0.11) & (pts_chroma[..., 0] < 0.12) & (pts_chroma[..., 1] < 0.10))
                & ~((pts_chroma[..., 0] > 0.02) & (pts_chroma[..., 1] < 0.14))
            )

        # Build exclusion mask for stationary boxes, active pick, already-queued items, and skips
        excl = np.zeros((ds_h, ds_w), dtype=bool)
        k_box = max(3, int(round(26.0 / s)) | 1)
        k_item = max(3, int(round(22.0 / s)) | 1)
        for bx in known_boxes.values():
            if bx.mask_bool is not None and bx.mask_bool.shape == (h, w):
                bm_ds = bx.mask_bool[::s, ::s].astype(np.uint8)
                excl |= cv2.dilate(bm_ds, np.ones((k_box, k_box), dtype=np.uint8), iterations=1) > 0
            else:
                bx_x, bx_y = float(bx.center_base[0]), float(bx.center_base[1])
                hx = 0.56 * float(bx.span_xy_m[0]) + 0.010
                hy = 0.56 * float(bx.span_xy_m[1]) + 0.010
                excl |= (np.abs(pts_chroma[..., 0] - bx_x) < hx) & (np.abs(pts_chroma[..., 1] - bx_y) < hy)

        if active_pick_xy is not None:
            apx, apy = float(active_pick_xy[0]), float(active_pick_xy[1])
            excl |= ((pts_chroma[..., 0] - apx) ** 2 + (pts_chroma[..., 1] - apy) ** 2) < (0.080**2)

        for it in ready_items:
            if it.mask_bool is not None and it.mask_bool.shape == (h, w):
                m_ds = it.mask_bool[::s, ::s].astype(np.uint8)
                m_dil = cv2.dilate(m_ds, np.ones((k_item, k_item), dtype=np.uint8), iterations=1) > 0
                excl |= m_dil
            ix, iy = float(it.center_base[0]), float(it.center_base[1])
            rad = max(0.048, 0.62 * float(it.width_major_m))
            excl |= ((pts_chroma[..., 0] - ix) ** 2 + (pts_chroma[..., 1] - iy) ** 2) < (rad**2)

        for sx, sy in skip_xys:
            excl |= ((pts_chroma[..., 0] - sx) ** 2 + (pts_chroma[..., 1] - sy) ** 2) < (0.050**2)

        self._cooldown_blobs = [(xy, exp) for (xy, exp) in self._cooldown_blobs if exp > ts]
        for cx, cy in [xy for (xy, _) in self._cooldown_blobs]:
            excl |= ((pts_chroma[..., 0] - cx) ** 2 + (pts_chroma[..., 1] - cy) ** 2) < (0.058**2)

        free_roi = in_roi & (~excl)
        chroma_free_roi = in_chroma_roi & (~excl)

        # 1. Human-hand overhead intrusion check (height > 23 cm outside boxes & dilated robot arm)
        # Dilate robot mask generously here so protruding shoulder cables/brackets (~28 cm tall)
        # never falsely latch human_intrusion while a real hand hovering over the table still triggers.
        k_tall = max(5, int(round(82.0 / s)) | 1)
        rob_tall_excl = cv2.dilate(
            rob_ds.astype(np.uint8), np.ones((k_tall, k_tall), dtype=np.uint8), iterations=1
        ) > 0
        base_tall_excl = (pts[..., 0] > -0.16) & (pts[..., 1] < 0.14)
        tall_intrusion = free_roi & (~rob_tall_excl) & (~base_tall_excl) & (height_map > self.human_height_m)
        tall_thresh_ds = max(30, int(round(320 / (s * s))))
        # 2. Dual-cue novel foreground: depth elevation + exposure-invariant Lab chroma change.
        elevated = free_roi & (height_map >= self.min_elev_m)
        elev_novel = elevated & (height_map <= self.max_item_height_m)
        assert self._ref_ab is not None and self._ref_valid is not None
        chroma_delta = ab - self._ref_ab
        chroma_diff = np.abs(chroma_delta[..., 0]) + np.abs(chroma_delta[..., 1])
        chroma_novel = chroma_free_roi & self._ref_valid & (chroma_diff >= self.chroma_diff_thresh)

        raw_novel = elevated | chroma_novel
        kernel = np.ones((3, 3), dtype=np.uint8)
        opened = cv2.morphologyEx(raw_novel.astype(np.uint8), cv2.MORPH_OPEN, kernel)

        # Identify border components before closing any gaps in the tabletop mask.
        _, open_labels, open_stats, _ = cv2.connectedComponentsWithStats(opened)
        margin = max(2, int(round(8.0 / s)))
        border_area_thresh = max(40, int(round(480 / (s * s))))
        at_border = self._border_components(open_stats, opened.shape, margin)
        check_border = at_border & (open_stats[:, cv2.CC_STAT_AREA] >= border_area_thresh)

        if lock_initial_border:
            self._init_static_border_excl = cv2.dilate(
                check_border[open_labels].astype(np.uint8), np.ones((5, 5), dtype=np.uint8)
            ) > 0
            self._init_static_border_ab = ab.copy()
            # Remember the fixture's appearance so a flat-depth arm replacing it
            # can still create a chroma foreground component.
            self._update_chroma_reference(
                free_roi & (~elevated | self._init_static_border_excl), ab, chroma_diff
            )
            self._prev_frame_rgb_ds = rgb_ds.copy()
            self._prev_frame_ab_ds = ab
            self._prev_border_robot_excl = None
            self.reset_stability()
            return Level1Decision(status="idle")

        initial_border_still = None
        if self._init_static_border_excl is not None and self._init_static_border_ab is not None:
            locked = self._init_static_border_excl
            init_delta = np.abs(ab[locked] - self._init_static_border_ab[locked])
            initial_border_still = locked.copy()
            initial_border_still[locked] = init_delta.sum(axis=1) < 10.0
            tall_intrusion &= ~initial_border_still

        # Border components use robust support below, including any very tall stereo outliers.
        if int(np.count_nonzero(tall_intrusion & ~check_border[open_labels])) >= tall_thresh_ds:
            self._prev_frame_rgb_ds = rgb_ds.copy()
            self._prev_frame_ab_ds = ab
            self._prev_border_robot_excl = robot_border_excl
            self.reset_stability()
            return Level1Decision(status="human_intrusion")

        # 3. Evaluate border motion separately from tabletop candidates.
        border_detail = self._check_border(
            open_labels, open_stats, check_border, valid, height_map, rgb_ds, ab,
            robot_border_excl=robot_border_excl, initial_border_still=initial_border_still,
            margin=margin, area_thresh=border_area_thresh, ts=ts, arm_moving=arm_moving,
        )
        self._prev_frame_rgb_ds = rgb_ds.copy()
        self._prev_frame_ab_ds = ab
        self._prev_border_robot_excl = robot_border_excl

        border_pixels = at_border[open_labels]
        tabletop_novel = elev_novel | chroma_novel
        if np.any(raw_novel & ~tabletop_novel & ~border_pixels):
            opened = cv2.morphologyEx(
                (tabletop_novel & ~border_pixels).astype(np.uint8), cv2.MORPH_OPEN, kernel
            )
        else:
            opened[border_pixels] = 0
        tabletop = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(tabletop)
        cand_mask = np.zeros((ds_h, ds_w), dtype=bool)
        centroids_xy: list[tuple[float, float]] = []
        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if not self.min_blob_area_ds <= area <= self.max_blob_area_ds:
                continue
            comp = labels == idx
            cand_mask |= comp
            comp_pts = pts_chroma[comp]
            centroids_xy.append(
                (float(np.median(comp_pts[:, 0])), float(np.median(comp_pts[:, 1])))
            )

        cand_area = int(np.count_nonzero(cand_mask))
        if border_detail:
            self.reset_stability()
            return Level1Decision(
                status="border_intrusion",
                blob_centroids_xy=tuple(centroids_xy),
                cand_area_ds=cand_area,
                detail=border_detail,
            )

        if cand_area < self.min_blob_area_ds:
            self._update_chroma_reference(free_roi & ~elev_novel, ab, chroma_diff)
            self.reset_stability()
            return Level1Decision(status="idle")

        # 4. Temporal settling / motion debounce across consecutive frames
        had_prev = (
            self._prev_cand_mask is not None
            and self._prev_robot_mask_ds is not None
            and self._prev_rgb_ds is not None
        )
        is_stable = False
        if had_prev:
            assert (
                self._prev_cand_mask is not None
                and self._prev_robot_mask_ds is not None
                and self._prev_rgb_ds is not None
            )
            unocc = (~rob_ds) & (~self._prev_robot_mask_ds)
            cur_u = cand_mask & unocc
            prev_u = self._prev_cand_mask & unocc
            inter = int(np.count_nonzero(cur_u & prev_u))
            union = int(np.count_nonzero(cur_u | prev_u))
            iou = float(inter) / float(max(1, union))
            overlap = cur_u & prev_u
            if np.any(overlap):
                diff_rgb = np.abs(
                    rgb_ds[overlap].astype(np.float32) - self._prev_rgb_ds[overlap].astype(np.float32)
                )
                rgb_motion = float(np.mean(diff_rgb))
            else:
                rgb_motion = 255.0

            if union > 0 and rgb_motion <= self.stable_rgb_motion_max:
                if iou >= self.stable_iou_thresh:
                    is_stable = True
                elif iou >= 0.35 and centroids_xy and len(centroids_xy) == len(self._prev_centroids_xy):
                    # Resilient fallback for translucent/glossy items whose depth mask edges jitter
                    # while RGB appearance and 2D centroids remain rock-steady.
                    all_close = all(
                        min(
                            float(np.hypot(cx - px, cy - py))
                            for (px, py) in self._prev_centroids_xy
                        )
                        <= self.stable_centroid_max_m
                        for (cx, cy) in centroids_xy
                    )
                    if all_close:
                        is_stable = True

        if is_stable:
            self._stable_streak += 1
            self._unstable_streak = 0
        else:
            self._stable_streak = 1
            self._stable_since_ts = ts
            self._unstable_streak = (self._unstable_streak + 1) if had_prev else 0

        self._prev_cand_mask = cand_mask
        self._prev_centroids_xy = tuple(centroids_xy)
        self._prev_robot_mask_ds = rob_ds.copy()
        self._prev_rgb_ds = self._prev_frame_rgb_ds

        elapsed_stable = ts - self._stable_since_ts
        if self._stable_streak >= self.min_stable_frames and elapsed_stable >= self.min_stable_s:
            streak_out = self._stable_streak
            self.reset_stability()
            return Level1Decision(
                status="trigger",
                blob_centroids_xy=tuple(centroids_xy),
                cand_area_ds=cand_area,
                stable_streak=streak_out,
            )

        if self._unstable_streak >= self.max_unstable_streak:
            return Level1Decision(
                status="unstable",
                blob_centroids_xy=tuple(centroids_xy),
                cand_area_ds=cand_area,
                stable_streak=0,
            )

        return Level1Decision(
            status="settling",
            blob_centroids_xy=tuple(centroids_xy),
            cand_area_ds=cand_area,
            stable_streak=self._stable_streak,
        )


class BackgroundSceneAnalyzer:
    """Asynchronous background worker that discovers and classifies new tabletop items via Qwen."""

    def __init__(
        self,
        *,
        state: SharedWorldState,
        cal: CameraCalibration,
        safety: LiteArmSafetyAndIk,
        capture_rgbd_fn: Callable[[], tuple[np.ndarray, np.ndarray]],
        get_q_arm_fn: Callable[[], np.ndarray],
        sam3_client: SAM3RemoteClient,
        qwen_client: QwenVLMRemoteClient | None,
        graspgen_client: GraspGenRemoteClient | None = None,
        item_prompt_to_box: Mapping[str, str],
        box_prompts_by_key: Mapping[str, Sequence[str]],
        fixed_table_z_m: float | None = -0.0085,
        custom_box_descriptions: Mapping[str, str] | None = None,
        vlm_instruction: str | None = None,
        session_dir: Path | None = None,
        session_tag: str = "",
        session_t0: float | None = None,
        poll_interval_s: float = 0.20,
        min_stable_frames: int = 2,
        min_stable_s: float = 0.35,
        owns_clients: bool = False,
        owned_extra_closers: Sequence[Callable[[], None]] = (),
        tracker: NovelForegroundTracker | None = None,
    ) -> None:
        self.state = state
        self.cal = cal
        self.safety = safety
        self._capture_rgbd_fn = capture_rgbd_fn
        self._get_q_arm_fn = get_q_arm_fn
        self._sam3_client = sam3_client
        self._qwen_client = qwen_client
        self._graspgen_client = graspgen_client
        self._item_prompt_to_box = dict(item_prompt_to_box)
        self._box_prompts_by_key = {k: tuple(v) for k, v in box_prompts_by_key.items()}
        self._fixed_table_z_m = fixed_table_z_m
        self._custom_box_descriptions = dict(custom_box_descriptions) if custom_box_descriptions else None
        self._vlm_instruction = vlm_instruction or None
        self._session_dir = session_dir
        self._session_tag = session_tag
        self._session_t0 = float(time.perf_counter() if session_t0 is None else session_t0)
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._owns_clients = bool(owns_clients)
        self._owned_extra_closers = list(owned_extra_closers)

        self.tracker = tracker or NovelForegroundTracker(
            cal,
            fixed_table_z_m=fixed_table_z_m,
            min_stable_frames=min_stable_frames,
            min_stable_s=min_stable_s,
        )

        self._stop = threading.Event()
        self._paused = threading.Event()
        self._main_gpu_busy = threading.Event()
        self._status_lock = threading.Lock()
        self._analyzing = False
        self._settling = False
        self._seq = 0
        self._last_diag_log_ts = 0.0
        self._last_diag_status = ""
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="bg-qwen-scene-analyzer", daemon=True
        )
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
        if self._owns_clients:
            try:
                self._sam3_client.close()
            except Exception:  # noqa: BLE001
                pass
            if self._qwen_client is not None:
                try:
                    self._qwen_client.close()
                except Exception:  # noqa: BLE001
                    pass
            if self._graspgen_client is not None:
                try:
                    self._graspgen_client.close()
                except Exception:  # noqa: BLE001
                    pass
        for closer in self._owned_extra_closers:
            try:
                closer()
            except Exception:  # noqa: BLE001
                pass

    def set_main_gpu_busy(self, busy: bool) -> None:
        """Signals that main thread is calling GraspGen / SAM3 so Level 2 yields briefly."""
        if busy:
            self._main_gpu_busy.set()
        else:
            self._main_gpu_busy.clear()

    @contextmanager
    def pause_for_main_scan(self, wait_timeout_s: float = 10.0) -> Iterator[None]:
        """Temporarily pauses new Level-2 launches while the main thread runs a clear-view scan."""
        self._paused.set()
        self._main_gpu_busy.set()
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        try:
            while self.is_analyzing() and time.monotonic() < deadline:
                time.sleep(0.05)
            yield
        finally:
            self.tracker.reset_stability()
            self._main_gpu_busy.clear()
            self._paused.clear()

    def is_analyzing(self) -> bool:
        with self._status_lock:
            return bool(self._analyzing)

    def is_settling(self) -> bool:
        with self._status_lock:
            return bool(self._settling)

    def is_busy(self) -> bool:
        """Returns True if Level-2 inference is in-flight OR Level-1 is tracking a settling blob."""
        with self._status_lock:
            return bool(self._analyzing or self._settling)

    def wait_until_idle(
        self,
        timeout_s: float = 12.0,
        *,
        stop_if_ready: bool = True,
        settling_timeout_s: float | None = None,
    ) -> bool:
        """Waits until in-flight Level-2 finishes (or a new item arrives in ready_items).

        Caps waiting on Level-1 ``_settling`` (when Level-2 has not yet launched) to
        ``settling_timeout_s`` so flickering noise or a lingering hand can never block
        the main loop for the full 12 s timeout.
        """
        now = time.monotonic()
        deadline = now + max(0.0, float(timeout_s))
        settle_cap = (
            max(0.0, float(settling_timeout_s))
            if settling_timeout_s is not None
            else min(
                float(timeout_s),
                max(1.2, float(self.tracker.min_stable_s) + 2.0 * float(self._poll_interval_s) + 0.4),
            )
        )
        settling_since: float | None = None
        while time.monotonic() < deadline:
            if stop_if_ready and self.state.ready_count() > 0:
                return True
            if self.is_analyzing():
                settling_since = None
            elif self.is_settling():
                t_now = time.monotonic()
                if settling_since is None:
                    settling_since = t_now
                elif (t_now - settling_since) >= settle_cap:
                    return False
            else:
                return True
            time.sleep(0.05)
        return not self.is_busy()

    def _build_bracketed_robot_mask(
        self,
        q_before: np.ndarray,
        q_after: np.ndarray,
        img_w: int,
        img_h: int,
        *,
        static_pad_m: float = 0.008,
        moving_pad_m: float = 0.016,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        arm_moving = float(np.max(np.abs(q_after - q_before))) > 0.015
        pad = float(moving_pad_m if arm_moving else static_pad_m)
        m_before = self.safety.build_robot_mask(
            q_before, 1.0, self.cal.k_mat, self.cal.base_to_pixel, img_w, img_h, radius_pad_m=pad
        )
        if arm_moving:
            m_after = self.safety.build_robot_mask(
                q_after, 1.0, self.cal.k_mat, self.cal.base_to_pixel, img_w, img_h, radius_pad_m=pad
            )
            return m_before | m_after, m_before, True
        return m_before, m_before, False

    def lock_initial_static_border(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        q_arm: np.ndarray,
        *,
        known_boxes: Mapping[str, DetectedBox],
        known_items: Sequence[DetectedItem],
    ) -> None:
        """Seeds Level 1 with the unobstructed scan before the worker starts."""
        h, w = depth_m.shape[:2]
        robot_mask, _, _ = self._build_bracketed_robot_mask(q_arm, q_arm, w, h)
        self.tracker.lock_initial_static_border(
            rgb, depth_m, robot_mask, known_boxes=known_boxes, known_items=known_items
        )

    def step_once(self, *, now_ts: float | None = None) -> str:
        """Runs one deterministic poll cycle (Level 1 + optional Level 2).

        Exposed directly so unit tests can drive the analyzer deterministically without sleeps.
        """
        if self._paused.is_set() or self._stop.is_set():
            with self._status_lock:
                self._settling = False
            return "paused"
        if self._main_gpu_busy.is_set():
            # Yield CPU/GIL and Thor GPU immediately while main thread runs IK or GraspGen
            with self._status_lock:
                self._settling = False
            return "main_busy"

        q_before = np.asarray(self._get_q_arm_fn(), dtype=np.float64)
        frame_ts = float(time.monotonic() if now_ts is None else now_ts)
        rgb, dep = self._capture_rgbd_fn()
        q_after = np.asarray(self._get_q_arm_fn(), dtype=np.float64)

        h, w = dep.shape[:2]
        rob_union, _rob_before, arm_moving = self._build_bracketed_robot_mask(q_before, q_after, w, h)
        boxes, active_xy, ready_items, skip_xys = self.state.snapshot_level1_exclusions()

        dec = self.tracker.update(
            rgb,
            dep,
            rob_union,
            known_boxes=boxes,
            active_pick_xy=active_xy,
            ready_items=ready_items,
            skip_xys=skip_xys,
            now_ts=frame_ts,
            arm_moving=arm_moving,
        )

        if dec.status != "trigger":
            with self._status_lock:
                self._settling = dec.status == "settling"
            if dec.status in ("human_intrusion", "border_intrusion", "unstable"):
                now_log = time.monotonic()
                if dec.status != self._last_diag_status or (now_log - self._last_diag_log_ts) >= 2.5:
                    self._last_diag_status = dec.status
                    self._last_diag_log_ts = now_log
                    detail = f", {dec.detail}" if dec.detail else ""
                    print(
                        f"[bg-qwen] Level-1 deferred ({dec.status}, blobs={len(dec.blob_centroids_xy)}, "
                        f"area_ds={dec.cand_area_ds}{detail})",
                        flush=True,
                    )
            elif dec.status == "idle":
                self._last_diag_status = ""
            # While idle and main GPU is free, pre-enrich any queued item lacking GraspGen
            # so foreground graspgen_wall_s drops to 0.000 s on subsequent Express picks!
            if (
                dec.status == "idle"
                and self._graspgen_client is not None
                and not self._main_gpu_busy.is_set()
                and not self._paused.is_set()
            ):
                self._preenrich_one_queued_item()
            return dec.status

        # Briefly yield if main thread is currently running GraspGen / main SAM3
        gpu_wait_deadline = time.monotonic() + 1.5
        while self._main_gpu_busy.is_set() and not self._stop.is_set() and time.monotonic() < gpu_wait_deadline:
            time.sleep(0.03)
        if self._paused.is_set() or self._stop.is_set():
            with self._status_lock:
                self._settling = False
            return "paused"
        if self._main_gpu_busy.is_set():
            # Yield CPU/GIL and Thor GPU immediately while main thread runs IK or GraspGen
            with self._status_lock:
                self._settling = False
            return "main_busy"

        self._run_level2(rgb, dep, q_after, rob_union, frame_ts, dec.blob_centroids_xy, arm_moving=arm_moving)
        return "analyzed"

    def _preenrich_one_queued_item(self) -> bool:
        if self._graspgen_client is None:
            return False
        nxt = self.state.find_next_unenriched_item()
        if nxt is None:
            return False
        xy, item, depth_m, cap_ts = nxt
        try:
            enriched, _ = enrich_item_with_graspgen(item, depth_m, self.cal, self._graspgen_client)
            return self.state.update_item_graspgen(xy, cap_ts, enriched)
        except Exception:  # noqa: BLE001
            return False

    def _run_level2(
        self,
        rgb: np.ndarray,
        dep: np.ndarray,
        q_after: np.ndarray,
        robot_mask_union: np.ndarray,
        frame_ts: float,
        trigger_centroids: Sequence[tuple[float, float]],
        *,
        arm_moving: bool = False,
    ) -> None:
        with self._status_lock:
            self._analyzing = True
            self._settling = False
            self._seq += 1
            seq = self._seq
        tag = f"bg{seq:02d}"
        t_rel = time.perf_counter() - self._session_t0
        sam3_s = 0.0
        qwen_s = 0.0
        som_path_str = ""
        err_str = ""
        added_items: list[DetectedItem] = []
        cache_added = 0

        try:
            cache_copy, hist_copy, themes_copy, boxes_copy = self.state.snapshot_cache_context()
            pre_cache_len = len(cache_copy)
            active_box_prompts = {} if boxes_copy else self._box_prompts_by_key

            det_items, det_boxes, stats = detect_items_and_boxes_rgbd_with_stats(
                rgb,
                dep,
                self.cal,
                sam3_client=self._sam3_client,
                graspgen_client=None,
                box_prompts_by_key=active_box_prompts,
                item_prompt_to_box=self._item_prompt_to_box,
                require_sam3=True,
                safety=self.safety,
                q_arm=q_after,
                extra_robot_mask=robot_mask_union,
                fixed_table_z_m=self._fixed_table_z_m,
            )
            sam3_s = float(stats.sam3_wall_s)

            merged_boxes = dict(boxes_copy)
            merged_boxes.update(det_boxes)

            # Defer any item substantially clipped by the moving robot arm (prevents arm-occluded
            # slivers from wasting Qwen tokens or entering the queue with skewed centroids), while
            # never rejecting unoccluded tabletop items sitting near the stationary OBSERVE_POSE_Q.
            rob_edge = (
                cv2.dilate(
                    robot_mask_union.astype(np.uint8),
                    np.ones((7, 7) if arm_moving else (3, 3), dtype=np.uint8),
                    iterations=1,
                )
                > 0
                if robot_mask_union is not None and np.any(robot_mask_union)
                else None
            )

            def _is_arm_clipped(it: DetectedItem) -> bool:
                if rob_edge is None or it.mask_bool is None or it.mask_bool.shape != rob_edge.shape:
                    return False
                area = max(1, int(np.count_nonzero(it.mask_bool)))
                ov = int(np.count_nonzero(it.mask_bool & rob_edge))
                if arm_moving:
                    return ov >= max(80, int(0.12 * area))
                return ov >= max(160, int(0.25 * area))

            # Filter out items inside boxes, clipped by the moving arm, or matching active/picked zones
            filtered_items = [
                it
                for it in det_items
                if not _inside_any_box(float(it.center_base[0]), float(it.center_base[1]), merged_boxes, item=it)
                and not _is_arm_clipped(it)
                and not self.state.is_stale_for_picked_zone(
                    (float(it.center_base[0]), float(it.center_base[1])), frame_ts
                )
            ]

            routed_items = filtered_items
            if self._qwen_client is not None and filtered_items:
                routed_items, qwen_s, som_rgb = classify_items_with_qwen(
                    rgb,
                    filtered_items,
                    merged_boxes,
                    self._qwen_client,
                    box_descriptions=self._custom_box_descriptions,
                    user_instruction=self._vlm_instruction,
                    semantic_cache=cache_copy,
                    box_history=hist_copy,
                    box_themes_out=themes_copy,
                    cache_radius_m=0.045,
                    allow_vlm_call=True,
                )
                if som_rgb is not None and self._session_dir is not None and self._session_tag:
                    self._session_dir.mkdir(parents=True, exist_ok=True)
                    som_path = self._session_dir / f"som_vlm_{self._session_tag}_{tag}.png"
                    cv2.imwrite(str(som_path), cv2.cvtColor(som_rgb, cv2.COLOR_RGB2BGR))
                    som_path_str = str(som_path)

            # Pre-enrich routed items with GraspGen ONLY while the robot is already busy moving/queued!
            # When the robot is idle at OBSERVE_POSE_Q, ingest IMMEDIATELY after Qwen so the arm wakes up
            # 0.32–1.30 s sooner (main thread runs lazy GraspGen on item #1 while background pre-enriches #2..N).
            if self._graspgen_client is not None and routed_items and self.state.is_robot_busy():
                pre_enriched: list[DetectedItem] = []
                for it in routed_items:
                    if it.target_box_key and it.mask_bool is not None and not it.graspgen_candidates:
                        it_gg, _ = enrich_item_with_graspgen(it, dep, self.cal, self._graspgen_client)
                        pre_enriched.append(it_gg)
                    else:
                        pre_enriched.append(it)
                routed_items = pre_enriched

            delta_cache = cache_copy[pre_cache_len:]
            added_items, cache_added = self.state.ingest_background_items(
                rgb,
                dep,
                routed_items,
                det_boxes,
                frame_ts=frame_ts,
                tag=tag,
                new_cache_entries=delta_cache,
                new_box_history=hist_copy,
                new_box_themes=themes_copy,
            )

            if added_items:
                summary = ", ".join(
                    f"{it.label}[{it.vlm_category}]->{it.target_box_key}({it.vlm_confidence:.2f})"
                    for it in added_items
                )
                print(
                    f"[bg-qwen] {tag} discovered {len(added_items)} new item(s) "
                    f"(sam3={sam3_s:.2f}s, qwen={qwen_s:.2f}s): {summary}",
                    flush=True,
                )
            elif cache_added == 0 and trigger_centroids:
                # SAM 3 found no valid object on this blob -> brief cooldown to prevent noise spin
                self.tracker.add_blob_cooldown(trigger_centroids, now_ts=time.monotonic())
        except Exception as exc:  # noqa: BLE001
            err_str = f"{exc.__class__.__name__}: {exc}"
            print(f"[bg-qwen] {tag} warning: {err_str}", flush=True)
            if trigger_centroids:
                self.tracker.add_blob_cooldown(trigger_centroids, now_ts=time.monotonic())
        finally:
            event = BackgroundAnalysisEvent(
                seq=seq,
                tag=tag,
                started_at_rel_s=t_rel,
                sam3_wall_s=sam3_s,
                qwen_wall_s=qwen_s,
                new_items_added=len(added_items),
                labels=tuple(f"{it.label}->{it.target_box_key}" for it in added_items),
                som_path=som_path_str,
                error=err_str,
                finished_at_rel_s=time.perf_counter() - self._session_t0,
            )
            self.state.record_bg_event(event)
            with self._status_lock:
                self._analyzing = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.step_once()
            except Exception as exc:  # noqa: BLE001
                with self._status_lock:
                    self._settling = False
                print(f"[bg-qwen] poll error: {exc}", flush=True)
                self._stop.wait(0.5)
                continue
            dt = time.monotonic() - t0
            self._stop.wait(max(0.02, self._poll_interval_s - dt))
