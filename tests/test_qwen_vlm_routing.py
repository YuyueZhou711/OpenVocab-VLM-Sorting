"""Unit tests for Qwen3.5-9B open-vocabulary Set-of-Mark classification & box routing."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from conveyor_sorting.perception.qwen_vlm_client import (
    VLMBatchResult,
    VLMObjectClassification,
    build_som_crop_grid,
    parse_vlm_batch_json,
    parse_vlm_batch_response,
)
from litearm_sim2real.pick_place_box import (
    DetectedBox,
    DetectedItem,
    _deduplicate_detected_items,
    classify_items_with_qwen,
)


def _make_item(
    xy: tuple[float, float],
    *,
    label: str = "small object",
    score: float = 0.80,
    mask: np.ndarray | None = None,
    area_px: int = 800,
    target_box_key: str = "",
) -> DetectedItem:
    return DetectedItem(
        center_base=np.array([xy[0], xy[1], 0.0], dtype=np.float64),
        table_z_m=0.0,
        top_z_m=0.04,
        height_m=0.04,
        width_minor_m=0.03,
        width_major_m=0.09,
        grasp_yaw_rad=0.0,
        centroid_uv=(120.0, 120.0),
        area_px=area_px,
        label=label,
        score=score,
        target_box_key=target_box_key,
        mask_bool=mask,
    )


def _make_boxes() -> dict[str, DetectedBox]:
    return {
        "white_box": DetectedBox(
            center_base=np.array([-0.15, 0.42, 0.0], dtype=np.float64),
            rim_z_m=0.06,
            span_xy_m=(0.18, 0.14),
            centroid_uv=(200.0, 80.0),
            score=0.92,
            label="white_box",
        ),
        "brown_box": DetectedBox(
            center_base=np.array([-0.35, 0.38, 0.0], dtype=np.float64),
            rim_z_m=0.11,
            span_xy_m=(0.22, 0.18),
            centroid_uv=(80.0, 90.0),
            score=0.95,
            label="brown_box",
        ),
    }


def test_build_som_crop_grid_layout_and_empty() -> None:
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    empty = build_som_crop_grid(rgb, [], tile_size=128)
    assert empty.shape == (128, 128, 3)

    m1 = np.zeros((480, 640), dtype=bool)
    m1[100:180, 150:220] = True
    m2 = np.zeros((480, 640), dtype=bool)
    m2[220:310, 300:380] = True
    m3 = np.zeros((480, 640), dtype=bool)
    m3[260:330, 80:160] = True
    m4 = np.zeros((480, 640), dtype=bool)
    m4[60:120, 400:490] = True

    grid = build_som_crop_grid(
        rgb,
        [
            (1, m1, (185.0, 140.0)),
            (2, m2, (340.0, 265.0)),
            (3, m3, (120.0, 295.0)),
            (4, m4, (445.0, 90.0)),
        ],
        tile_size=160,
    )
    # 4 objects -> 2x2 grid of 160x160 tiles
    assert grid.shape == (320, 320, 3)
    assert grid.dtype == np.uint8
    # Green contour pixels should be drawn onto the tiles
    green_mask = (grid[..., 1] > 200) & (grid[..., 0] < 40) & (grid[..., 2] < 120)
    assert int(np.count_nonzero(green_mask)) > 50


def test_parse_vlm_batch_json_variants() -> None:
    raw = """```json
    [
      {"id": "#1", "name": "blue utility knife", "category": "tool", "box": "white_box", "conf": 0.94},
      {"id": 2, "name": "peach juice bottle", "category": "beverage", "box": "brown", "conf": 0.97},
      {"id": 3, "name": "mousepad QR logo", "category": "background", "box": "skip", "conf": 0.99},
      {"id": 99, "name": "out of range", "category": "other", "box": "white_box", "conf": 0.50}
    ]
    ```"""
    parsed = parse_vlm_batch_json(raw, ["white_box", "brown_box"], [1, 2, 3])
    assert set(parsed.keys()) == {1, 2, 3}
    assert parsed[1].object_name == "blue utility knife"
    assert parsed[1].target_box == "white_box"
    assert parsed[2].target_box == "brown_box"  # soft substring match "brown" -> "brown_box"
    assert parsed[3].target_box == ""  # "skip" maps to empty target_box

    wrapped = (
        '{"box_themes": {"white_box": "electronics & cables", "brown_box": "fresh fruit"}, '
        '"items": [{"index": 1, "object_name": "usb cable", "category": "electronics", "target_box": "white_box", "confidence": 0.91},'
        ' {"index": 2, "object_name": "apple", "category": "fruit", "target_box": "brown_box", "confidence": 0.96}]}'
    )
    parsed2, themes2 = parse_vlm_batch_response(wrapped, ["white_box", "brown_box"], [1, 2])
    assert parsed2[1].object_name == "usb cable"
    assert parsed2[1].target_box == "white_box"
    assert parsed2[2].object_name == "apple"
    assert parsed2[2].target_box == "brown_box"
    assert themes2 == {"white_box": "electronics & cables", "brown_box": "fresh fruit"}


def test_parse_compact_pipe_protocol() -> None:
    raw = """T:white_box=Electronics;brown_box=Beverages
1|Wireless Mouse|Electronics|white_box
2|Peach Juice Bottle|Beverage|brown_box|0.97
3|QR Code|background|skip
"""
    parsed, themes = parse_vlm_batch_response(raw, ["white_box", "brown_box"], [1, 2, 3])
    assert themes == {"white_box": "Electronics", "brown_box": "Beverages"}
    assert set(parsed.keys()) == {1, 2, 3}
    assert parsed[1].object_name == "Wireless Mouse"
    assert parsed[1].target_box == "white_box"
    assert parsed[1].confidence == 0.95
    assert parsed[2].object_name == "Peach Juice Bottle"
    assert parsed[2].target_box == "brown_box"
    assert parsed[2].confidence == 0.97
    assert parsed[3].target_box == ""


def test_deduplicate_detected_items_prefers_full_object_and_keeps_adjacent_pens() -> None:
    h, w = 240, 320
    # Full bottle mask vs cap-only sub-mask (cap has higher score, but bottle strictly contains cap)
    m_bottle = np.zeros((h, w), dtype=bool)
    m_bottle[40:160, 60:110] = True  # area = 6000
    m_cap = np.zeros((h, w), dtype=bool)
    m_cap[40:70, 70:100] = True  # area = 900, 100% contained in m_bottle

    # Two parallel pens with zero pixel overlap
    m_pen1 = np.zeros((h, w), dtype=bool)
    m_pen1[100:112, 160:260] = True
    m_pen2 = np.zeros((h, w), dtype=bool)
    m_pen2[116:128, 160:260] = True

    items = [
        _make_item((-0.10, 0.25), label="small object", score=0.92, mask=m_cap, area_px=900),
        _make_item((-0.10, 0.25), label="bottle", score=0.84, mask=m_bottle, area_px=6000),
        _make_item((-0.02, 0.28), label="pen", score=0.88, mask=m_pen1, area_px=1200),
        _make_item((-0.02, 0.26), label="marker", score=0.85, mask=m_pen2, area_px=1200),
    ]
    deduped = _deduplicate_detected_items(items)
    assert len(deduped) == 3
    labels = {it.label for it in deduped}
    assert labels == {"bottle", "pen", "marker"}


class _FakeQwenClient:
    def __init__(
        self,
        responses: list[dict[int, VLMObjectClassification]],
        themes: list[dict[str, str]] | None = None,
    ) -> None:
        self._responses = list(responses)
        self._themes = list(themes) if themes is not None else [{} for _ in responses]
        self.calls: list[dict[str, Any]] = []

    def classify_and_route_batch(
        self,
        rgb: np.ndarray,
        objects: Sequence[tuple[int, np.ndarray | None, tuple[float, float]]],
        available_boxes: Mapping[str, str],
        *,
        user_instruction: str | None = None,
        box_history: Mapping[str, Sequence[str]] | None = None,
        object_hints: Mapping[int, str] | None = None,
        tile_size: int = 224,
        max_tokens: int | None = None,
        enable_thinking: bool = False,
    ) -> VLMBatchResult:
        self.calls.append(
            {
                "n_objects": len(objects),
                "boxes": dict(available_boxes),
                "instruction": user_instruction,
                "box_history": {k: list(v) for k, v in (box_history or {}).items()},
                "object_hints": dict(object_hints or {}),
            }
        )
        cls_map = self._responses.pop(0)
        theme_map = self._themes.pop(0)
        return VLMBatchResult(
            classifications=cls_map,
            raw_text="{}",
            wall_ms=1250.0,
            server_timing_ms={"total": 1200.0},
            som_montage_rgb=np.zeros((tile_size, tile_size, 3), dtype=np.uint8),
            box_themes=theme_map,
        )


def test_classify_items_with_qwen_open_vocab_skip_and_cache() -> None:
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = _make_boxes()
    items_initial = [
        _make_item((-0.12, 0.22), label="small object"),
        _make_item((-0.02, 0.25), label="object"),
        _make_item((-0.20, 0.18), label="small object"),  # mousepad QR code -> skip
    ]
    fake_client = _FakeQwenClient(
        responses=[
            {
                1: VLMObjectClassification(1, "usb charger", "electronics", "white_box", 0.93),
                2: VLMObjectClassification(2, "apple", "fruit", "brown_box", 0.96),
                3: VLMObjectClassification(3, "printed QR code", "background", "", 0.99),
            },
            {
                1: VLMObjectClassification(1, "aa battery", "electronics", "white_box", 0.95),
            },
        ],
        themes=[
            {"white_box": "electronics", "brown_box": "fruit"},
            {"white_box": "electronics"},
        ],
    )
    cache: list[dict[str, Any]] = []
    history: dict[str, list[str]] = {}
    discovered_themes: dict[str, str] = {}

    # Cycle 1: 1 batch call with ZERO item-category priors in box descriptions
    routed1, wall1, som1 = classify_items_with_qwen(
        rgb,
        items_initial,
        boxes,
        fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
        box_history=history,
        box_themes_out=discovered_themes,
    )
    assert len(fake_client.calls) == 1
    assert fake_client.calls[0]["n_objects"] == 3
    assert fake_client.calls[0]["instruction"] is None
    assert len(fake_client.calls[0]["object_hints"]) == 3
    assert all("h=" in h for h in fake_client.calls[0]["object_hints"].values())
    # Verify box descriptions contain ONLY physical measurements, no hardcoded item types
    for desc in fake_client.calls[0]["boxes"].values():
        assert "no predefined item type" in desc
        assert "pen" not in desc.lower() and "bottle" not in desc.lower()
    assert discovered_themes == {"white_box": "electronics", "brown_box": "fruit"}
    assert wall1 == 1.25
    assert som1 is not None
    assert [(it.label, it.vlm_category, it.target_box_key) for it in routed1] == [
        ("usb charger", "electronics", "white_box"),
        ("apple", "fruit", "brown_box"),
    ]

    # Cycle 1 verify scan: same objects slightly jittered + same QR code -> 0 VLM calls!
    items_verify = [
        _make_item((-0.115, 0.224), label="object"),
        _make_item((-0.198, 0.182), label="small object"),  # cached skip
    ]
    routed2, wall2, som2 = classify_items_with_qwen(
        rgb,
        items_verify,
        boxes,
        fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
        box_history=history,
        box_themes_out=discovered_themes,
    )
    assert len(fake_client.calls) == 1  # NO second VLM call!
    assert wall2 == 0.0
    assert som2 is None
    assert len(routed2) == 1
    assert routed2[0].label == "usb charger"
    assert routed2[0].target_box_key == "white_box"

    # New unseen arbitrary object placed -> calls VLM ONLY for that 1 new tile WITH box_history
    items_new = [
        _make_item((-0.118, 0.222), label="small object"),  # cached
        _make_item((0.05, 0.30), label="item"),  # brand new
    ]
    routed3, wall3, som3 = classify_items_with_qwen(
        rgb,
        items_new,
        boxes,
        fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
        box_history=history,
        box_themes_out=discovered_themes,
    )
    assert len(fake_client.calls) == 2
    assert fake_client.calls[1]["n_objects"] == 1
    assert fake_client.calls[1]["box_history"] == {
        "white_box": ["usb charger (electronics)"],
        "brown_box": ["apple (fruit)"],
    }
    assert wall3 == 1.25
    assert som3 is not None
    assert [(it.label, it.target_box_key) for it in routed3] == [
        ("usb charger", "white_box"),
        ("aa battery", "white_box"),
    ]


def test_verify_forbids_qwen_and_non_object_keyword_guard() -> None:
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = _make_boxes()
    # Even if Qwen forgets to set box="skip" on a QR Code or mousepad, code guard skips it!
    fake_client = _FakeQwenClient(
        responses=[
            {
                1: VLMObjectClassification(1, "Mouse", "Electronics", "white_box", 0.98),
                2: VLMObjectClassification(2, "QR Code", "Electronics", "white_box", 0.98),
                3: VLMObjectClassification(3, "mousepad", "Electronics", "white_box", 0.95),
            }
        ],
        themes=[{"white_box": "Electronics"}],
    )
    cache: list[dict[str, Any]] = []
    routed, wall_s, _ = classify_items_with_qwen(
        rgb,
        [
            _make_item((-0.10, 0.25), label="object"),
            _make_item((-0.25, 0.12), label="small object"),
            _make_item((-0.22, 0.15), label="small object"),
        ],
        boxes,
        fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
        allow_vlm_call=True,
    )
    assert len(fake_client.calls) == 1
    assert wall_s == 1.25
    # Both QR Code and mousepad must be forced to skip; only Mouse survives
    assert [(it.label, it.target_box_key) for it in routed] == [("Mouse", "white_box")]

    # During verify (allow_vlm_call=False), an uncached transient robot-base artifact
    # MUST NOT trigger Qwen3.5-9B at all (0.000 s) and must be dropped!
    routed_ver, wall_ver, som_ver = classify_items_with_qwen(
        rgb,
        [
            _make_item((-0.105, 0.255), label="object"),  # cached Mouse
            _make_item((0.06, 0.09), label="small object"),  # uncached transient artifact
        ],
        boxes,
        fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
        cache_radius_m=0.065,
        allow_vlm_call=False,
    )
    assert len(fake_client.calls) == 1  # ZERO additional VLM call!
    assert wall_ver == 0.0
    assert som_ver is None
    assert [(it.label, it.target_box_key) for it in routed_ver] == [("Mouse", "white_box")]

