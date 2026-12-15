"""Unit tests for background change-triggered SAM 3 + Qwen3.5-9B async analyzer."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest

from conveyor_sorting.perception.async_scene_analyzer import (
    BackgroundSceneAnalyzer,
    NovelForegroundTracker,
    SharedWorldState,
)
from conveyor_sorting.perception.qwen_vlm_client import VLMBatchResult, VLMObjectClassification
from conveyor_sorting.perception.sam3_client import SAM3Detection, SAM3Response
from litearm_sim2real.config_cal import CameraCalibration, load_calibration_bundle, load_camera_config
from litearm_sim2real.constants import D405_CONFIG_DIR
from litearm_sim2real.pick_place_box import (
    OBSERVE_POSE_Q,
    DetectedBox,
    DetectedItem,
    classify_items_with_qwen,
)
from litearm_sim2real.safety import LiteArmSafetyAndIk


def _make_item(
    xy: tuple[float, float],
    *,
    label: str = "object",
    target_box: str = "white_box",
    category: str = "tool",
    h: float = 0.03,
    w_min: float = 0.02,
    w_maj: float = 0.12,
    mask: np.ndarray | None = None,
) -> DetectedItem:
    return DetectedItem(
        center_base=np.array([xy[0], xy[1], -0.0062], dtype=np.float64),
        table_z_m=-0.0062,
        top_z_m=-0.0062 + h,
        height_m=h,
        width_minor_m=w_min,
        width_major_m=w_maj,
        grasp_yaw_rad=0.0,
        centroid_uv=(320.0, 240.0),
        area_px=1200,
        label=label,
        score=0.92,
        target_box_key=target_box,
        mask_bool=mask,
        vlm_category=category,
        vlm_confidence=0.95,
    )


def _make_box(label: str, xy: tuple[float, float], span: tuple[float, float]) -> DetectedBox:
    return DetectedBox(
        center_base=np.array([xy[0], xy[1], -0.0062], dtype=np.float64),
        rim_z_m=0.070,
        span_xy_m=span,
        centroid_uv=(200.0, 200.0),
        score=0.95,
        label=label,
    )


def _build_synthetic_table_scene(cal, img_w: int = 1280, img_h: int = 720, table_z: float = -0.0062):
    """Creates a realistic synthetic overhead RGB-D tabletop matching calibrated D405 extrinsics."""
    u_g, v_g = np.meshgrid(np.arange(img_w, dtype=np.float64), np.arange(img_h, dtype=np.float64))
    fx, fy = float(cal.k_mat[0, 0]), float(cal.k_mat[1, 1])
    cx, cy = float(cal.k_mat[0, 2]), float(cal.k_mat[1, 2])
    rays_cam = np.stack([(u_g - cx) / fx, (v_g - cy) / fy, np.ones_like(u_g)], axis=-1)
    rays_base = rays_cam @ cal.r_base_cam.T
    cam_origin = cal.p_base_cam
    t = (table_z - cam_origin[2]) / np.where(np.abs(rays_base[..., 2]) > 1e-6, rays_base[..., 2], -1.0)
    dep = np.where((t > 0.25) & (t < 1.20), t, 0.70).astype(np.float32)
    rgb = np.full((img_h, img_w, 3), (70, 120, 80), dtype=np.uint8)
    return rgb, dep


def _paint_3d_object(
    cal,
    rgb: np.ndarray,
    dep: np.ndarray,
    xy: tuple[float, float],
    *,
    radius_m: float = 0.025,
    height_m: float = 0.035,
    color_rgb: tuple[int, int, int] = (230, 50, 40),
    table_z: float = -0.0062,
) -> np.ndarray:
    """Renders a raised synthetic 3D object patch onto RGB and Depth images and returns its mask."""
    h, w = dep.shape[:2]
    uv = cal.base_to_pixel(np.array([xy[0], xy[1], table_z + height_m], dtype=np.float64))
    u0, v0 = int(round(float(uv[0]))), int(round(float(uv[1])))
    r_px = max(14, int(round(float(cal.k_mat[0, 0]) * radius_m / 0.68)))
    yy, xx = np.ogrid[:h, :w]
    mask = ((xx - u0) ** 2 + (yy - v0) ** 2) <= (r_px**2)
    # Raise object top toward camera by reducing depth along optical axis
    # Compute exact depth of z = table_z + height_m at masked pixels
    fx, fy = float(cal.k_mat[0, 0]), float(cal.k_mat[1, 1])
    cx, cy = float(cal.k_mat[0, 2]), float(cal.k_mat[1, 2])
    ys, xs = np.where(mask)
    if len(xs) > 0:
        rays_cam = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs, dtype=np.float64)], axis=-1)
        rays_base = rays_cam @ cal.r_base_cam.T
        t = (table_z + height_m - cal.p_base_cam[2]) / rays_base[:, 2]
        dep[ys, xs] = t.astype(np.float32)
        rgb[ys, xs] = color_rgb
    return mask


class _FakeQwenClient:
    def __init__(self, responses: list[dict[int, VLMObjectClassification]]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def classify_and_route_batch(
        self,
        rgb: np.ndarray,
        objects,
        available_boxes,
        *,
        user_instruction=None,
        box_history=None,
        object_hints=None,
        tile_size=224,
        **_kwargs,
    ) -> VLMBatchResult:
        self.calls.append(
            {
                "n_objects": len(objects),
                "box_history": {k: list(v) for k, v in (box_history or {}).items()},
                "hints": dict(object_hints or {}),
            }
        )
        mapping = self._responses.pop(0) if self._responses else {}
        return VLMBatchResult(
            classifications=mapping,
            raw_text="fake",
            wall_ms=120.0,
            server_timing_ms={},
            som_montage_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
            box_themes={"white_box": "stationery / tool", "brown_box": "food"},
        )

    def close(self) -> None:
        pass


class _FakeSAM3Client:
    def __init__(self, dets_fn):
        self._dets_fn = dets_fn
        self.call_count = 0

    def segment(self, rgb: np.ndarray, **_kwargs) -> SAM3Response:
        self.call_count += 1
        h, w = rgb.shape[:2]
        return SAM3Response(
            width=w,
            height=h,
            detections=tuple(self._dets_fn(self.call_count, rgb)),
            timing_ms={"total_ms": 80.0},
        )

    def close(self) -> None:
        pass


def test_shared_world_state_evicts_picked_cache_and_blocks_stale_resurrection():
    state = SharedWorldState()
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    dep = np.full((120, 160), 0.70, dtype=np.float32)

    pen = _make_item((-0.15, 0.25), label="pen", target_box="white_box", category="stationery")
    state.seed_from_scan(
        rgb,
        dep,
        [pen],
        boxes,
        captured_at=10.0,
        tag="initial",
        new_cache_entries=[
            {
                "xy": (-0.15, 0.25),
                "label": "pen",
                "category": "stationery",
                "target_box": "white_box",
                "confidence": 0.96,
            }
        ],
        new_box_history={"white_box": ["pen (stationery)"]},
        new_box_themes={"white_box": "stationery"},
    )
    assert state.ready_count() == 1
    assert len(state.semantic_cache) == 1

    # Arm picks the pen at t=11.0 -> queue entry & XY semantic cache evicted, history/themes preserved
    evicted = state.mark_item_picked((-0.15, 0.25), now_ts=11.0)
    assert evicted == 1
    assert state.ready_count() == 0
    assert len(state.semantic_cache) == 0
    assert state.box_history["white_box"] == ["pen (stationery)"]
    assert state.box_themes["white_box"] == "stationery"

    # A stale background inference from frame_ts=10.5 (BEFORE t=11.0 drop) MUST be ignored!
    added_stale, cache_stale = state.ingest_background_items(
        rgb,
        dep,
        [pen],
        boxes,
        frame_ts=10.5,
        tag="bg_stale",
        new_cache_entries=[
            {
                "xy": (-0.15, 0.25),
                "label": "pen",
                "category": "stationery",
                "target_box": "white_box",
                "confidence": 0.96,
            }
        ],
    )
    assert added_stale == []
    assert cache_stale == 0
    assert state.ready_count() == 0
    assert len(state.semantic_cache) == 0

    # A new item (snack) placed at the EXACT SAME spot (-0.15, 0.25) at frame_ts=12.0 > 11.0
    # must NOT inherit "pen" from cache; Qwen runs and routes it to brown_box!
    cache_copy, hist_copy, themes_copy, boxes_copy = state.snapshot_cache_context()
    raw_snack = _make_item((-0.15, 0.25), label="object", target_box="", category="")
    fake_qwen = _FakeQwenClient(
        [
            {
                1: VLMObjectClassification(
                    index=1,
                    object_name="snack",
                    category="food",
                    target_box="brown_box",
                    confidence=0.94,
                )
            }
        ]
    )
    routed, _, _ = classify_items_with_qwen(
        rgb,
        [raw_snack],
        boxes_copy,
        fake_qwen,  # type: ignore[arg-type]
        semantic_cache=cache_copy,
        box_history=hist_copy,
        box_themes_out=themes_copy,
        allow_vlm_call=True,
    )
    assert len(fake_qwen.calls) == 1
    assert fake_qwen.calls[0]["box_history"]["white_box"] == ["pen (stationery)"]
    assert routed[0].label == "snack"
    assert routed[0].target_box_key == "brown_box"

    added_new, cache_new = state.ingest_background_items(
        rgb,
        dep,
        routed,
        boxes,
        frame_ts=12.0,
        tag="bg01",
        new_cache_entries=cache_copy,
        new_box_history=hist_copy,
        new_box_themes=themes_copy,
    )
    assert len(added_new) == 1
    assert cache_new == 1
    assert state.ready_count() == 1
    assert state.ready_items[0].item.label == "snack"
    assert state.ready_items[0].item.target_box_key == "brown_box"


def test_level1_novel_foreground_tracker_filters_hand_and_debounces_new_item():
    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(D405_CONFIG_DIR)
    cal = full_cal.camera
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)
    tracker = NovelForegroundTracker(
        cal,
        fixed_table_z_m=-0.0062,
        min_stable_frames=2,
        min_stable_s=0.50,
    )
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }

    # 1. Empty table -> idle (initializes Lab chroma baseline too)
    rgb_empty, dep_empty = _build_synthetic_table_scene(cal, img_w=w, img_h=h)
    dec0 = tracker.update(
        rgb_empty, dep_empty, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=1.0
    )
    assert dec0.status == "idle"

    # 2. Existing queued item at (-0.12, 0.28) -> excluded -> still idle!
    rgb_exist, dep_exist = rgb_empty.copy(), dep_empty.copy()
    m_exist = _paint_3d_object(cal, rgb_exist, dep_exist, (-0.12, 0.28), radius_m=0.028, height_m=0.032)
    existing_item = _make_item((-0.12, 0.28), label="mouse", mask=m_exist)
    dec1 = tracker.update(
        rgb_exist,
        dep_exist,
        None,
        known_boxes=boxes,
        active_pick_xy=None,
        ready_items=[existing_item],
        now_ts=1.4,
    )
    assert dec1.status == "idle"

    # 3. Hovering human hand (height = 0.28 m > 0.23 m) -> human_intrusion, no trigger!
    rgb_hand, dep_hand = rgb_exist.copy(), dep_exist.copy()
    _paint_3d_object(cal, rgb_hand, dep_hand, (-0.28, 0.24), radius_m=0.045, height_m=0.28)
    dec_hand = tracker.update(
        rgb_hand,
        dep_hand,
        None,
        known_boxes=boxes,
        active_pick_xy=None,
        ready_items=[existing_item],
        now_ts=1.8,
    )
    assert dec_hand.status == "human_intrusion"

    # 4. New object placed at (-0.28, 0.24): frame 1 -> settling, frame 2 after 0.6s -> trigger!
    rgb_new, dep_new = rgb_exist.copy(), dep_exist.copy()
    _paint_3d_object(cal, rgb_new, dep_new, (-0.28, 0.24), radius_m=0.025, height_m=0.030, color_rgb=(20, 60, 230))
    dec_s1 = tracker.update(
        rgb_new,
        dep_new,
        None,
        known_boxes=boxes,
        active_pick_xy=None,
        ready_items=[existing_item],
        now_ts=2.0,
    )
    assert dec_s1.status == "settling"
    assert dec_s1.stable_streak == 1

    # Too soon (0.2 s < 0.50 s) -> still settling
    dec_s2 = tracker.update(
        rgb_new,
        dep_new,
        None,
        known_boxes=boxes,
        active_pick_xy=None,
        ready_items=[existing_item],
        now_ts=2.2,
    )
    assert dec_s2.status == "settling"
    assert dec_s2.stable_streak == 2

    # Settled >= 0.50 s -> triggers Level 2!
    dec_trig = tracker.update(
        rgb_new,
        dep_new,
        None,
        known_boxes=boxes,
        active_pick_xy=None,
        ready_items=[existing_item],
        now_ts=2.6,
    )
    assert dec_trig.status == "trigger"
    assert len(dec_trig.blob_centroids_xy) >= 1


def test_background_analyzer_end_to_end_classifies_only_new_item_while_picking():
    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(D405_CONFIG_DIR)
    cal = full_cal.camera
    safety = LiteArmSafetyAndIk(mount_plane=full_cal.mount_plane, table_z_m=-0.0032)
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)

    state = SharedWorldState()
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }

    rgb_base, dep_base = _build_synthetic_table_scene(cal, img_w=w, img_h=h)
    m_mouse = _paint_3d_object(cal, rgb_base, dep_base, (-0.10, 0.28), radius_m=0.028, height_m=0.032)
    mouse_item = _make_item((-0.10, 0.28), label="mouse", target_box="white_box", category="electronics", mask=m_mouse)

    state.seed_from_scan(
        rgb_base,
        dep_base,
        [mouse_item],
        boxes,
        captured_at=1.0,
        tag="initial",
        new_cache_entries=[
            {
                "xy": (-0.10, 0.28),
                "label": "mouse",
                "category": "electronics",
                "target_box": "white_box",
                "confidence": 0.95,
            }
        ],
        new_box_history={"white_box": ["mouse (electronics)"]},
        new_box_themes={"white_box": "electronics"},
    )
    # Main arm starts actively picking the mouse
    state.set_active_pick((-0.10, 0.28))

    # User places a brand new screwdriver at (-0.26, 0.22) while arm is picking the mouse!
    rgb_with_new, dep_with_new = rgb_base.copy(), dep_base.copy()
    m_new = _paint_3d_object(
        cal, rgb_with_new, dep_with_new, (-0.26, 0.22), radius_m=0.022, height_m=0.028, color_rgb=(240, 180, 20)
    )

    # Fake SAM 3 detects BOTH mouse (still visible) and new screwdriver
    def _fake_dets(_call_idx, _rgb):
        return [
            SAM3Detection(
                concept="item", prompt="object", score=0.91, box_xyxy=(0, 0, 10, 10), area_px=int(m_mouse.sum()), mask=m_mouse
            ),
            SAM3Detection(
                concept="item", prompt="tool", score=0.93, box_xyxy=(0, 0, 10, 10), area_px=int(m_new.sum()), mask=m_new
            ),
        ]

    fake_sam3 = _FakeSAM3Client(_fake_dets)
    fake_qwen = _FakeQwenClient(
        [
            {
                1: VLMObjectClassification(
                    index=1,
                    object_name="screwdriver",
                    category="tool",
                    target_box="white_box",
                    confidence=0.96,
                )
            }
        ]
    )

    analyzer = BackgroundSceneAnalyzer(
        state=state,
        cal=cal,
        safety=safety,
        capture_rgbd_fn=lambda: (rgb_with_new.copy(), dep_with_new.copy()),
        get_q_arm_fn=lambda: OBSERVE_POSE_Q.copy(),
        sam3_client=fake_sam3,  # type: ignore[arg-type]
        qwen_client=fake_qwen,  # type: ignore[arg-type]
        item_prompt_to_box={"object": "", "tool": ""},
        box_prompts_by_key={"white_box": ("white box",), "brown_box": ("cardboard box",)},
        fixed_table_z_m=-0.0062,
        min_stable_frames=2,
        min_stable_s=0.50,
    )

    # Tick 1: detects new blob -> settling (0 SAM 3 / Qwen calls!)
    st1 = analyzer.step_once(now_ts=2.0)
    assert st1 == "settling"
    assert analyzer.is_busy()
    assert fake_sam3.call_count == 0
    assert len(fake_qwen.calls) == 0

    # Tick 2 (>= 0.50 s later): settled -> runs Level 2 SAM 3 + Qwen!
    st2 = analyzer.step_once(now_ts=2.6)
    assert st2 == "analyzed"
    assert not analyzer.is_busy()
    assert fake_sam3.call_count == 1
    # Mouse was filtered by active_pick_xy BEFORE Qwen, so Qwen only received 1 tile!
    assert len(fake_qwen.calls) == 1
    assert fake_qwen.calls[0]["n_objects"] == 1
    assert fake_qwen.calls[0]["box_history"]["white_box"] == ["mouse (electronics)"]

    # Main arm finishes dropping mouse -> screwdriver is ALREADY queued for Express pick!
    state.mark_item_picked((-0.10, 0.28), now_ts=3.0)
    ready_entries, _ = state.get_ready_items_snapshot()
    assert len(ready_entries) == 1
    assert ready_entries[0].item.label == "screwdriver"
    assert ready_entries[0].item.target_box_key == "white_box"
    assert ready_entries[0].source_tag == "bg01"
    assert len(state.bg_events) == 1
    assert state.bg_events[0].new_items_added == 1


def test_safety_build_robot_mask_thread_safe_concurrent_with_ik():
    """Verifies build_robot_mask uses isolated MjData so background masking never races with IK."""
    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cal = full_cal.camera
    safety = LiteArmSafetyAndIk(mount_plane=full_cal.mount_plane, table_z_m=-0.0032)

    errors: list[BaseException] = []
    stop = threading.Event()

    def _mask_worker() -> None:
        try:
            q = OBSERVE_POSE_Q.copy()
            for i in range(40):
                if stop.is_set():
                    break
                q_mod = q + 0.01 * np.sin(i)
                m = safety.build_robot_mask(q_mod, 1.0, cal.k_mat, cal.base_to_pixel, 424, 240)
                assert m.shape == (240, 424)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    th = threading.Thread(target=_mask_worker, daemon=True)
    th.start()
    try:
        t_obs = safety.fk_pad_tcp(OBSERVE_POSE_Q)
        for _ in range(25):
            q_sol = safety.solve_se3_ik(
                t_obs[:3, 3],
                t_obs[:3, :3],
                q_seed=OBSERVE_POSE_Q,
                enforce_safety=True,
                only_given_seed=True,
            )
            assert safety.check_joints_safe(q_sol) is None
    finally:
        stop.set()
        th.join(timeout=5.0)
    assert not errors, f"Concurrent mask/IK raised errors: {errors}"


def test_level1_border_intrusion_and_flat_chroma_pen_trigger():
    """Verifies border-touching human arms are rejected while flat chroma-only pens still trigger."""
    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(D405_CONFIG_DIR)
    cal = full_cal.camera
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)
    tracker = NovelForegroundTracker(
        cal,
        fixed_table_z_m=-0.0062,
        min_stable_frames=2,
        min_stable_s=0.50,
    )
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }

    # Initialize empty-table Lab chroma baseline
    rgb_empty, dep_empty = _build_synthetic_table_scene(cal, img_w=w, img_h=h)
    assert (
        tracker.update(
            rgb_empty, dep_empty, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=1.0
        ).status
        == "idle"
    )

    # Human arm entering from camera left border (touches x=0..6 inside ROI) -> border_intrusion
    rgb_arm, dep_arm = rgb_empty.copy(), dep_empty.copy()
    # Find an ROI row near image edge and paint a large border-connected chroma+elev blob
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = cal.pixel_depth_to_base(u_g, v_g, dep_arm)
    in_roi = (pts[..., 0] >= -0.48) & (pts[..., 0] <= 0.12) & (pts[..., 1] >= 0.06) & (pts[..., 1] <= 0.58)
    ys_edge, xs_edge = np.where(in_roi & ((u_g < 40) | (v_g < 40) | (u_g >= w - 40) | (v_g >= h - 40)))
    if len(xs_edge) >= 600:
        # Paint a contiguous block touching the border inside ROI
        arm_mask = in_roi & ((u_g < 60) | (v_g < 60) | (u_g >= w - 60) | (v_g >= h - 60))
        rgb_arm[arm_mask] = (220, 170, 140)
        dec_border = tracker.update(
            rgb_arm, dep_arm, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=1.5
        )
        assert dec_border.status == "border_intrusion"

    # Ultra-flat bright blue pen (depth flush with table, height=0 mm, only Lab chroma changed!)
    rgb_flat, dep_flat = rgb_empty.copy(), dep_empty.copy()
    uv = cal.base_to_pixel(np.array([-0.22, 0.24, -0.0062], dtype=np.float64))
    u0, v0 = int(round(float(uv[0]))), int(round(float(uv[1])))
    rgb_flat[max(0, v0 - 12) : min(h, v0 + 12), max(0, u0 - 45) : min(w, u0 + 45)] = (25, 45, 240)

    d1 = tracker.update(
        rgb_flat, dep_flat, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.0
    )
    assert d1.status == "settling"
    d2 = tracker.update(
        rgb_flat, dep_flat, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.6
    )
    assert d2.status == "trigger"

    # After cooldown on that blob centroid, same un-segmented noise does not immediately re-trigger
    tracker.add_blob_cooldown(d2.blob_centroids_xy, now_ts=2.6)
    d3 = tracker.update(
        rgb_flat, dep_flat, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=3.0
    )
    assert d3.status == "idle"


def test_level1_translucent_depth_dropout_and_unstable_flicker_cap():
    """Verifies translucent depth dropouts still settle & trigger, while erratic flicker exits settling."""
    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(D405_CONFIG_DIR)
    cal = full_cal.camera
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)
    tracker = NovelForegroundTracker(
        cal,
        fixed_table_z_m=-0.0062,
        min_stable_frames=2,
        min_stable_s=0.45,
        max_unstable_streak=4,
    )
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }

    rgb_empty, dep_empty = _build_synthetic_table_scene(cal, img_w=w, img_h=h)
    assert (
        tracker.update(
            rgb_empty, dep_empty, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=1.0
        ).status
        == "idle"
    )

    # Translucent container: bright off-white color, 70% depth pixels randomly zeroed out each frame!
    rng = np.random.default_rng(42)
    rgb_trans, dep_full = rgb_empty.copy(), dep_empty.copy()
    mask_obj = _paint_3d_object(
        cal, rgb_trans, dep_full, (-0.17, 0.22), radius_m=0.032, height_m=0.016, color_rgb=(235, 235, 240)
    )
    ys, xs = np.where(mask_obj)

    dep_f1 = dep_full.copy()
    drop1 = rng.random(len(xs)) < 0.70
    dep_f1[ys[drop1], xs[drop1]] = 0.0
    d1 = tracker.update(
        rgb_trans, dep_f1, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.0
    )
    assert d1.status == "settling"

    dep_f2 = dep_full.copy()
    drop2 = rng.random(len(xs)) < 0.70
    dep_f2[ys[drop2], xs[drop2]] = 0.0
    d2 = tracker.update(
        rgb_trans, dep_f2, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.55
    )
    assert d2.status == "trigger"

    # Erratic jumping blob (never stays in the same spot) must eventually emit "unstable" instead of
    # holding status="settling" forever.
    statuses = []
    spots = [(-0.24, 0.20), (-0.10, 0.32), (-0.22, 0.30), (-0.12, 0.18), (-0.25, 0.24), (-0.11, 0.30)]
    for i, xy in enumerate(spots):
        r_j, d_j = rgb_empty.copy(), dep_empty.copy()
        _paint_3d_object(cal, r_j, d_j, xy, radius_m=0.025, height_m=0.025, color_rgb=(220, 40, 200))
        dec = tracker.update(
            r_j, d_j, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=5.0 + i * 0.25
        )
        statuses.append(dec.status)
    assert statuses[-1] == "unstable"


def test_wait_until_idle_caps_settling_never_dead_stalls():
    """Verifies wait_until_idle does not block for timeout_s=12s when only _settling is True."""
    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cal = full_cal.camera
    safety = LiteArmSafetyAndIk(mount_plane=full_cal.mount_plane, table_z_m=-0.0032)
    state = SharedWorldState()
    fake_sam3 = _FakeSAM3Client(lambda _n, _rgb: [])
    analyzer = BackgroundSceneAnalyzer(
        state=state,
        cal=cal,
        safety=safety,
        capture_rgbd_fn=lambda: (np.zeros((64, 64, 3), dtype=np.uint8), np.full((64, 64), 0.7, dtype=np.float32)),
        get_q_arm_fn=lambda: OBSERVE_POSE_Q.copy(),
        sam3_client=fake_sam3,  # type: ignore[arg-type]
        qwen_client=None,
        item_prompt_to_box={"object": "white_box"},
        box_prompts_by_key={"white_box": ("white box",)},
    )
    with analyzer._status_lock:
        analyzer._settling = True
        analyzer._analyzing = False

    t0 = time.monotonic()
    ok = analyzer.wait_until_idle(timeout_s=12.0, settling_timeout_s=0.15)
    dt = time.monotonic() - t0
    assert ok is False
    assert dt < 0.8, f"wait_until_idle stalled for {dt:.2f}s on _settling!"


def test_static_observe_pose_center_item_not_clipped_and_lift_unlocks_same_spot():
    """Verifies items near OBSERVE_POSE_Q are not discarded by _is_arm_clipped and lift unlocks same XY."""
    from litearm_sim2real.constants import DEFAULT_CONFIG_DIR

    full_cal = load_calibration_bundle(DEFAULT_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(DEFAULT_CONFIG_DIR)
    cal = full_cal.camera
    safety = LiteArmSafetyAndIk(mount_plane=full_cal.mount_plane, table_z_m=-0.0055)
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)

    state = SharedWorldState()
    boxes = {
        "white_box": _make_box("white_box", (-0.175, 0.492), (0.18, 0.25)),
        "brown_box": _make_box("brown_box", (-0.434, 0.424), (0.18, 0.20)),
    }
    rgb_base, dep_base = _build_synthetic_table_scene(cal, img_w=w, img_h=h, table_z=-0.0085)
    # Exact center-workspace coordinates from run 20261209_095205 c11 (-0.174, 0.182)
    pick_xy = (-0.174, 0.182)
    m_item = _paint_3d_object(
        cal, rgb_base, dep_base, pick_xy, radius_m=0.036, height_m=0.018, color_rgb=(230, 230, 235), table_z=-0.0085
    )

    # Simulate item lifted off table at t=5.0 -> unlocks active_pick_xy & evicts cache immediately!
    state.set_active_pick(pick_xy)
    state.mark_item_picked(pick_xy, now_ts=5.0)
    assert state.active_pick_xy is None

    def _fake_dets(_call_idx, _rgb):
        return [
            SAM3Detection(
                concept="item", prompt="container", score=0.92, box_xyxy=(0, 0, 10, 10), area_px=int(m_item.sum()), mask=m_item
            )
        ]

    fake_sam3 = _FakeSAM3Client(_fake_dets)
    fake_qwen = _FakeQwenClient(
        [
            {
                1: VLMObjectClassification(
                    index=1,
                    object_name="container",
                    category="storage",
                    target_box="white_box",
                    confidence=0.95,
                )
            }
        ]
    )
    analyzer = BackgroundSceneAnalyzer(
        state=state,
        cal=cal,
        safety=safety,
        capture_rgbd_fn=lambda: (rgb_base.copy(), dep_base.copy()),
        get_q_arm_fn=lambda: OBSERVE_POSE_Q.copy(),
        sam3_client=fake_sam3,  # type: ignore[arg-type]
        qwen_client=fake_qwen,  # type: ignore[arg-type]
        item_prompt_to_box={"container": ""},
        box_prompts_by_key={"white_box": ("white box",), "brown_box": ("cardboard box",)},
        fixed_table_z_m=-0.0085,
        min_stable_frames=2,
        min_stable_s=0.45,
    )
    assert analyzer.step_once(now_ts=6.0) == "settling"
    assert analyzer.step_once(now_ts=6.55) == "analyzed"
    ready_entries, _ = state.get_ready_items_snapshot()
    assert len(ready_entries) == 1
    assert ready_entries[0].item.label == "container"
    assert ready_entries[0].item.target_box_key == "white_box"


def test_observe_pose_skips_redundant_unfold_entry_and_exit():
    """Verifies OBSERVE_POSE_Q plans direct entry/exit when safe while folded REST_Q keeps unfold."""
    from litearm_sim2real.constants import DEFAULT_CONFIG_DIR, REST_Q
    from litearm_sim2real.pick_place_box import PickPlaceBoxController

    ctrl = PickPlaceBoxController(
        config_dir=DEFAULT_CONFIG_DIR,
        skip_safety_setup=True,
        table_z_m=-0.0085 + 0.005 - 0.002,
        gravity_sag_z_m=0.005,
        motion_time_scale=0.60,
        max_joint_speed_rad_s=1.20,
    )
    box = _make_box("white_box", (-0.175, 0.492), (0.18, 0.25))
    it = _make_item((-0.162, 0.208), label="container", target_box="white_box", h=0.023, w_min=0.068, w_maj=0.095)

    plan_obs = ctrl.plan_pick_and_place(
        it, box, q_start=OBSERVE_POSE_Q, q_return=OBSERVE_POSE_Q, end_at_unfold=False
    )
    assert plan_obs.skip_unfold_entry is True
    assert plan_obs.skip_unfold_exit is True
    assert np.allclose(plan_obs.q_post_place, OBSERVE_POSE_Q, atol=1e-3)

    plan_rest = ctrl.plan_pick_and_place(
        it, box, q_start=REST_Q, q_return=OBSERVE_POSE_Q, end_at_unfold=False
    )
    assert plan_rest.skip_unfold_entry is False

    # Multi-item batch chaining uses q_return=None with end_at_unfold=True (never both!)
    plan_chain = ctrl.plan_pick_and_place(
        it, box, q_start=OBSERVE_POSE_Q, q_return=None, end_at_unfold=True
    )
    assert plan_chain.end_at_unfold is True
    assert plan_chain.skip_unfold_entry is True
    assert not np.allclose(plan_chain.q_post_place, OBSERVE_POSE_Q, atol=0.1)


def test_level1_neutral_chroma_triggers_and_ema_does_not_absorb():
    """Verifies neutral dark/gray objects on dark green mat trigger cleanly without EMA absorption."""
    import cv2

    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(D405_CONFIG_DIR)
    cal = full_cal.camera
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)
    tracker = NovelForegroundTracker(
        cal,
        fixed_table_z_m=-0.0062,
        min_stable_frames=2,
        min_stable_s=0.35,
    )
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }

    # Realistic dark teal-green workspace mat matching Lab ab ~ [104, 127]
    rgb_empty, dep_empty = _build_synthetic_table_scene(cal, img_w=w, img_h=h)
    rgb_empty[:] = (40, 102, 86)
    assert (
        tracker.update(
            rgb_empty, dep_empty, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=1.0
        ).status
        == "idle"
    )
    ref_ab_initial = tracker._ref_ab.copy()

    # Even if a tiny neutral speck appears below min_blob_area_ds for 15 frames, EMA must NOT absorb it
    rgb_speck = rgb_empty.copy()
    uv = cal.base_to_pixel(np.array([-0.15, 0.23, -0.0062], dtype=np.float64))
    u0, v0 = int(round(float(uv[0]))), int(round(float(uv[1])))
    rgb_speck[v0 - 3 : v0 + 3, u0 - 3 : u0 + 3] = (35, 35, 35)
    for k in range(15):
        assert (
            tracker.update(
                rgb_speck, dep_empty, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.0 + 0.2 * k
            ).status
            == "idle"
        )
    assert np.allclose(tracker._ref_ab[v0 // tracker.stride, u0 // tracker.stride], ref_ab_initial[v0 // tracker.stride, u0 // tracker.stride], atol=1.5)

    # Full neutral matte-black puck (depth flush/dropout -> chroma-only!) must settle & trigger
    rgb_puck = rgb_empty.copy()
    dep_puck = dep_empty.copy()
    cv2.circle(rgb_puck, (u0, v0), 26, (30, 30, 30), thickness=-1)
    cv2.circle(dep_puck, (u0, v0), 26, 0.0, thickness=-1)
    assert (
        tracker.update(
            rgb_puck, dep_puck, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=6.0
        ).status
        == "settling"
    )
    assert (
        tracker.update(
            rgb_puck, dep_puck, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=6.45
        ).status
        == "trigger"
    )


def test_idle_level2_ingests_without_blocking_on_graspgen(monkeypatch):
    """Verifies _run_level2 skips synchronous GraspGen when robot is idle, but pre-enriches when busy."""
    from conveyor_sorting.perception import async_scene_analyzer as asa

    full_cal = load_calibration_bundle(D405_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(D405_CONFIG_DIR)
    cal = full_cal.camera
    safety = LiteArmSafetyAndIk(mount_plane=full_cal.mount_plane, table_z_m=-0.0032)
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)

    rgb_scene, dep_scene = _build_synthetic_table_scene(cal, img_w=w, img_h=h)
    m_item = _paint_3d_object(
        cal, rgb_scene, dep_scene, (-0.22, 0.24), radius_m=0.032, height_m=0.04, color_rgb=(220, 40, 40)
    )
    boxes = {
        "white_box": _make_box("white_box", (-0.18, 0.50), (0.19, 0.14)),
        "brown_box": _make_box("brown_box", (-0.38, 0.42), (0.17, 0.20)),
    }

    gg_calls = []

    def _fake_enrich(it, dep, c, client):
        gg_calls.append(it.label)
        return it, 0.30

    monkeypatch.setattr(asa, "enrich_item_with_graspgen", _fake_enrich)

    def _mk_analyzer(state: SharedWorldState) -> BackgroundSceneAnalyzer:
        fake_sam3 = _FakeSAM3Client(
            lambda _n, _rgb: [
                SAM3Detection(
                    concept="item", prompt="object", score=0.92, box_xyxy=(0, 0, 10, 10), area_px=int(m_item.sum()), mask=m_item
                )
            ]
        )
        fake_qwen = _FakeQwenClient(
            [
                {
                    1: VLMObjectClassification(
                        index=1, object_name="box", category="snack", target_box="brown_box", confidence=0.95
                    )
                }
            ]
        )
        return BackgroundSceneAnalyzer(
            state=state,
            cal=cal,
            safety=safety,
            capture_rgbd_fn=lambda: (rgb_scene.copy(), dep_scene.copy()),
            get_q_arm_fn=lambda: OBSERVE_POSE_Q.copy(),
            sam3_client=fake_sam3,  # type: ignore[arg-type]
            qwen_client=fake_qwen,  # type: ignore[arg-type]
            graspgen_client=object(),  # type: ignore[arg-type]
            item_prompt_to_box={"object": ""},
            box_prompts_by_key={"white_box": ("white box",), "brown_box": ("cardboard box",)},
            fixed_table_z_m=-0.0062,
            min_stable_frames=2,
            min_stable_s=0.35,
        )

    # Case 1: Robot IDLE -> ingests immediately without synchronous GraspGen wait
    st_idle = SharedWorldState()
    st_idle.merge_boxes(boxes)
    az_idle = _mk_analyzer(st_idle)
    assert az_idle.step_once(now_ts=1.0) == "settling"
    assert az_idle.step_once(now_ts=1.45) == "analyzed"
    assert st_idle.ready_count() == 1
    assert len(gg_calls) == 0

    # Case 2: Robot BUSY (active_pick_xy set elsewhere) -> pre-enriches in background
    st_busy = SharedWorldState()
    st_busy.merge_boxes(boxes)
    st_busy.set_active_pick((-0.05, 0.25))
    az_busy = _mk_analyzer(st_busy)
    assert az_busy.step_once(now_ts=2.0) == "settling"
    assert az_busy.step_once(now_ts=2.45) == "analyzed"
    assert st_busy.ready_count() == 1
    assert len(gg_calls) == 1


def test_level1_nudged_box_border_wall_does_not_permanently_deadlock():
    """Verifies a stationary 8.2 cm box rim shifted at the camera border auto-clears after grace_s."""
    from litearm_sim2real.constants import DEFAULT_CONFIG_DIR

    full_cal = load_calibration_bundle(DEFAULT_CONFIG_DIR, skip_safety_setup=True)
    cam_cfg = load_camera_config(DEFAULT_CONFIG_DIR)
    cal = full_cal.camera
    w, h = int(cam_cfg.image_width), int(cam_cfg.image_height)
    tracker = NovelForegroundTracker(
        cal,
        fixed_table_z_m=-0.0085,
        min_stable_frames=2,
        min_stable_s=0.35,
        static_border_grace_s=1.0,
    )
    boxes = {
        "white_box": _make_box("white_box", (-0.196, 0.507), (0.18, 0.24)),
        "brown_box": _make_box("brown_box", (-0.442, 0.424), (0.18, 0.20)),
    }

    rgb_empty, dep_empty = _build_synthetic_table_scene(cal, img_w=w, img_h=h, table_z=-0.0085)
    assert (
        tracker.update(
            rgb_empty, dep_empty, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=1.0
        ).status
        == "idle"
    )

    # Simulate white_box nudged right (+44 px at top border v=0..65, u=385..430, rim h=8.2 cm)
    # plus a real tabletop item placed in the center of the workspace!
    rgb_nudged = rgb_empty.copy()
    dep_nudged = dep_empty.copy()
    rgb_nudged[0:65, 385:430] = (245, 245, 245)
    dep_nudged[0:65, 385:430] = np.maximum(0.25, dep_nudged[0:65, 385:430] - 0.082)
    _paint_3d_object(
        cal, rgb_nudged, dep_nudged, (-0.12, 0.26), radius_m=0.032, height_m=0.025, color_rgb=(220, 40, 40), table_z=-0.0085
    )

    # Frame 1 (just appeared, moving vs empty): MUST still guard as border_intrusion
    assert (
        tracker.update(
            rgb_nudged, dep_nudged, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.0
        ).status
        == "border_intrusion"
    )
    # Frame 2 (first static frame -> starts static grace timer): still border_intrusion
    assert (
        tracker.update(
            rgb_nudged, dep_nudged, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.3
        ).status
        == "border_intrusion"
    )
    # Frame 3 (still within 1.0 s grace): still border_intrusion
    assert (
        tracker.update(
            rgb_nudged, dep_nudged, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=2.9
        ).status
        == "border_intrusion"
    )
    # After 1.0 s motionless -> static shifted box rim is ignored, center item settles & triggers!
    assert (
        tracker.update(
            rgb_nudged, dep_nudged, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=3.4
        ).status
        == "settling"
    )
    dec_trig = tracker.update(
        rgb_nudged, dep_nudged, None, known_boxes=boxes, active_pick_xy=None, ready_items=[], now_ts=3.85
    )
    assert dec_trig.status == "trigger"
    assert len(dec_trig.blob_centroids_xy) == 1




@pytest.fixture
def border_scene():
    """A nadir camera with the whole image inside the Level-1 tabletop ROI."""
    width, height = 360, 240
    k = np.array([[500.0, 0.0, width / 2], [0.0, 500.0, height / 2], [0.0, 0.0, 1.0]])
    cal = CameraCalibration(
        k_mat=k,
        k_inv=np.linalg.inv(k),
        r_base_cam=np.diag([1.0, -1.0, -1.0]),
        p_base_cam=np.array([-0.20, 0.30, 0.70]),
        xy_matrix=np.eye(2),
        xy_matrix_inv=np.eye(2),
        xy_shift=np.zeros(2),
        depth_z_bias_m=0.0,
        image_width=width,
        image_height=height,
    )
    rgb, depth = _build_synthetic_table_scene(cal, img_w=width, img_h=height, table_z=0.0)
    tracker = NovelForegroundTracker(cal, fixed_table_z_m=0.0, static_border_grace_s=1.0)
    return tracker, rgb, depth


def _border_update(tracker, rgb, depth, ts, *, robot_mask=None, arm_moving=False, ready_items=()):
    return tracker.update(
        rgb,
        depth,
        robot_mask,
        known_boxes={},
        active_pick_xy=None,
        ready_items=ready_items,
        now_ts=ts,
        arm_moving=arm_moving,
    )


@pytest.mark.parametrize(
    ("base_depth", "outlier_height", "expected_p90"),
    [(0.0, 0.20, "0.000"), (0.68, 0.20, "0.200"), (0.0, 0.26, "0.000")],
)
def test_level1_border_height_rejects_flying_pixels(border_scene, base_depth, outlier_height, expected_p90):
    tracker, rgb, depth = border_scene
    assert _border_update(tracker, rgb, depth, 1.0).status == "idle"

    rgb[0:60, 120:180] = (30, 30, 30)
    depth[0:60, 120:180] = base_depth
    depth[0:60, 120:132] = 0.70 - outlier_height
    appeared = _border_update(tracker, rgb, depth, 1.2)
    assert appeared.status == "border_intrusion"
    assert "reason=moving" in appeared.detail
    assert f"p90={expected_p90}" in appeared.detail
    if base_depth == 0.0:
        assert "valid_ratio=0.20" in appeared.detail
        assert "p75=0.000" in appeared.detail
    else:
        assert "p75=0.020" in appeared.detail

    rgb[100:124, 150:186] = (210, 40, 40)
    depth[100:124, 150:186] -= 0.025
    assert _border_update(tracker, rgb, depth, 1.4).status == "settling"
    settled = _border_update(tracker, rgb, depth, 1.8)
    assert settled.status == "trigger"
    assert len(settled.blob_centroids_xy) == 1


def test_level1_border_shadow_keeps_grace_and_skin_motion_still_blocks(border_scene):
    tracker, rgb, depth = border_scene
    assert _border_update(tracker, rgb, depth, 1.0).status == "idle"
    rgb[0:60, 120:180] = (55, 55, 55)
    depth[0:60, 120:180] -= 0.082
    assert "reason=moving" in _border_update(tracker, rgb, depth, 1.2).detail
    assert "reason=grace" in _border_update(tracker, rgb, depth, 1.4).detail

    shadow = rgb - np.uint8(25)
    in_shadow = _border_update(tracker, shadow, depth, 1.8)
    assert in_shadow.status == "border_intrusion"
    assert "reason=grace" in in_shadow.detail
    assert "ab_diff=0.0" in in_shadow.detail
    assert "rgb_zm=0.0" in in_shadow.detail
    assert _border_update(tracker, rgb, depth, 2.5).status == "idle"

    # An arm with flat depth covers the cached fixture itself.
    rgb[0:60, 120:180] = (220, 170, 140)
    assert "reason=moving" in _border_update(tracker, rgb, depth, 2.7).detail
    # Real motion invalidates the cache. The now-stationary mid-height region needs grace again.
    assert "reason=grace" in _border_update(tracker, rgb, depth, 2.9).detail


def test_level1_achromatic_texture_motion_blocks_border(border_scene):
    tracker, rgb, depth = border_scene
    rgb[0:60, 120:180] = (245, 245, 245)
    depth[0:60, 120:180] -= 0.082
    assert "reason=grace" in _border_update(tracker, rgb, depth, 1.0).detail
    assert _border_update(tracker, rgb, depth, 2.1).status == "idle"

    # An achromatic sleeve covers the white rim and introduces a strong spatial intensity change.
    rgb[0:30, 120:180] = (35, 35, 35)
    rgb[30:60, 120:180] = (85, 85, 85)
    decision = _border_update(tracker, rgb, depth, 2.3)
    assert decision.status == "border_intrusion"
    assert "reason=moving" in decision.detail
    assert "ab_diff=0.0" in decision.detail
    assert "rgb_zm=25.0" in decision.detail


def test_level1_static_border_cache_survives_flicker_and_expires_after_three_misses(border_scene):
    tracker, rgb, empty_depth = border_scene
    assert _border_update(tracker, rgb, empty_depth, 1.0).status == "idle"
    rim_depth = empty_depth.copy()
    rim_depth[0:60, 120:180] -= 0.082
    assert "reason=grace" in _border_update(tracker, rgb, rim_depth, 1.2).detail

    # Two misses within grace do not start the timer over.
    assert _border_update(tracker, rgb, empty_depth, 1.4).status == "idle"
    assert _border_update(tracker, rgb, empty_depth, 1.6).status == "idle"
    assert _border_update(tracker, rgb, rim_depth, 2.3).status == "idle"

    assert _border_update(tracker, rgb, empty_depth, 2.5).status == "idle"
    # Robot occlusion pauses the cache's missing-frame updates.
    robot_mask = np.zeros(empty_depth.shape, dtype=bool)
    robot_mask[0:60, 120:180] = True
    hidden_rgb = rgb.copy()
    hidden_rgb[0:60, 120:180] = (50, 55, 200)
    for ts in (2.7, 2.9, 3.1):
        assert _border_update(
            tracker, hidden_rgb, rim_depth, ts, robot_mask=robot_mask, arm_moving=True
        ).status == "idle"
    assert _border_update(tracker, rgb, empty_depth, 3.3).status == "idle"

    jittered_depth = empty_depth.copy()
    jittered_depth[0:60, 123:183] -= 0.082
    assert _border_update(tracker, rgb, jittered_depth, 3.5).status == "idle"

    for ts in (3.7, 3.9, 4.1):
        assert _border_update(tracker, rgb, empty_depth, ts).status == "idle"
    assert "reason=grace" in _border_update(tracker, rgb, jittered_depth, 4.3).detail


@pytest.mark.parametrize("fixture_height", [0.19, 0.26])
def test_level1_scan_locks_tall_fixture_but_excludes_known_items(border_scene, fixture_height):
    tracker, rgb, depth = border_scene
    fixture = np.s_[0:60, 120:180]
    rgb[fixture] = (30, 30, 30)
    depth[fixture] -= fixture_height

    known_mask = np.zeros(depth.shape, dtype=bool)
    known_mask[0:60, 240:300] = True
    depth[known_mask] -= 0.19
    known_item = _make_item((-0.08, 0.39), mask=known_mask)
    tracker.lock_initial_static_border(rgb, depth, None, known_boxes={}, known_items=[known_item])

    rgb[100:124, 150:186] = (210, 40, 40)
    depth[100:124, 150:186] -= 0.025
    assert _border_update(tracker, rgb, depth, 2.0, ready_items=[known_item]).status == "settling"
    decision = _border_update(tracker, rgb, depth, 2.4, ready_items=[known_item])
    assert decision.status == "trigger"
    assert len(decision.blob_centroids_xy) == 1

    # With the item's exclusion removed, it still blocks as a tall border component.
    unmasked = _border_update(tracker, rgb, depth, 2.6)
    assert "reason=tall" in unmasked.detail

    # The startup footprint still detects an arm replacing the fixture.
    rgb[fixture] = (220, 170, 140)
    depth[fixture] = 0.70
    assert "reason=moving" in _border_update(tracker, rgb, depth, 2.8, ready_items=[known_item]).detail


def test_background_border_log_counts_tabletop_blob_across_narrow_gap(border_scene, capsys):
    tracker, rgb, depth = border_scene
    robot_mask = np.zeros(depth.shape, dtype=bool)
    robot_mask[0:60, 108:117] = True

    class MaskSafety:
        def build_robot_mask(self, *_args, **_kwargs):
            return robot_mask

    fake_sam = _FakeSAM3Client(lambda *_: [])
    q = np.zeros(7)
    move_robot = True

    def capture():
        if move_robot:
            q[0] += 0.03
        return rgb, depth

    analyzer = BackgroundSceneAnalyzer(
        state=SharedWorldState(),
        cal=tracker.cal,
        safety=MaskSafety(),
        capture_rgbd_fn=capture,
        get_q_arm_fn=lambda: q.copy(),
        sam3_client=fake_sam,
        qwen_client=None,
        item_prompt_to_box={},
        box_prompts_by_key={},
        tracker=tracker,
    )
    analyzer.lock_initial_static_border(rgb, depth, q, known_boxes={}, known_items=[])
    rgb[0:60, 120:132] = (190, 35, 210)  # Just outside the nominal robot mask.
    rgb[66:96, 120:180] = (210, 40, 40)
    depth[66:96, 120:180] -= 0.025
    assert analyzer.step_once(now_ts=1.0) == "settling"

    # A real arm outside the robot padding now reaches the border. Closing the two-pixel
    # downsampled gap would otherwise join the tabletop item to the arm component.
    rgb[0:60, 120:180] = (220, 170, 140)
    assert analyzer.step_once(now_ts=1.2) == "border_intrusion"
    log = capsys.readouterr().out
    assert "Level-1 deferred (border_intrusion, blobs=1, area_ds=200" in log
    for field in ("edge=top", "reason=moving", "bbox=", "p75=", "p90=", "ab_diff=", "rgb_zm="):
        assert field in log
    assert fake_sam.call_count == 0


def test_level1_shallow_border_static_rim_and_flat_shadow_do_not_block_tabletop(border_scene):
    """P0+P1: shallow static mid-height rims and shallow flat shadows are locally discarded."""
    tracker, rgb, depth = border_scene
    assert _border_update(tracker, rgb, depth, 1.0).status == "idle"

    # Place a real tabletop item in the center
    rgb[110:134, 150:186] = (210, 40, 40)
    depth[110:134, 150:186] -= 0.025
    assert _border_update(tracker, rgb, depth, 1.2).status == "settling"

    # A shallow flat shadow / chromatic flicker (<= 48 px from top edge, height=0) must NOT
    # interrupt or reset the tabletop item's settling streak!
    rgb_shadow = rgb.copy()
    rgb_shadow[0:36, 120:200] = (220, 170, 140)
    dec_trig = _border_update(tracker, rgb_shadow, depth, 1.6)
    assert dec_trig.status == "trigger"
    assert len(dec_trig.blob_centroids_xy) == 1

    # A shallow stationary 8.2 cm box rim (<= 48 px from top edge) after appearing must be
    # locally discarded immediately without delaying tabletop settling!
    rgb_rim = rgb.copy()
    dep_rim = depth.copy()
    rgb_rim[0:36, 120:200] = (245, 245, 245)
    dep_rim[0:36, 120:200] -= 0.082
    # First frame: elevated (8.2 cm >= 5 cm) & moving -> blocks as real entering hand
    first = _border_update(tracker, rgb_rim, dep_rim, 2.0)
    assert first.status == "border_intrusion"
    assert "reason=moving" in first.detail
    # Next frames: now stationary & shallow (< 16 cm) -> locally ignored immediately, center settles!
    assert _border_update(tracker, rgb_rim, dep_rim, 2.2).status == "settling"
    settled = _border_update(tracker, rgb_rim, dep_rim, 2.6)
    assert settled.status == "trigger"
    assert len(settled.blob_centroids_xy) == 1


def test_level1_shallow_tall_static_border_uses_grace_instead_of_permanent_deadlock(border_scene):
    """P0+P1: tall static lip hugging only the shallow border strip auto-clears after grace_s."""
    tracker, rgb, depth = border_scene
    assert _border_update(tracker, rgb, depth, 1.0).status == "idle"

    # Tall 18 cm edge lip confined to the outer 36 px (<= 48 px shallow band)
    rgb[0:36, 120:200] = (240, 240, 240)
    depth[0:36, 120:200] -= 0.18
    assert "reason=moving" in _border_update(tracker, rgb, depth, 1.2).detail
    grace_dec = _border_update(tracker, rgb, depth, 1.4)
    assert grace_dec.status == "border_intrusion"
    assert "reason=grace" in grace_dec.detail

    # After static_border_grace_s (1.0 s), it promotes to _ignored_border_mask and unblocks tabletop!
    rgb[110:134, 150:186] = (210, 40, 40)
    depth[110:134, 150:186] -= 0.025
    assert _border_update(tracker, rgb, depth, 2.5).status == "settling"
    trig = _border_update(tracker, rgb, depth, 2.9)
    assert trig.status == "trigger"
    assert len(trig.blob_centroids_xy) == 1

